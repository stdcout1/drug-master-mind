"""Ollama access for every generative role in the pipeline.

One :class:`LocalLLM` is shared by the planner, coverage checker, organizer, and
writer so the underlying HTTP connection and any loaded model stay warm across
sections and across drugs in a batch run.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from typing import Any

from ollama import Client


class ModelError(RuntimeError):
    """A local model failed to produce usable output."""


def salvage_json_object(content: str) -> dict[str, Any] | None:
    """Recover the complete prefix of a JSON object that was cut off mid-write.

    A response that hits ``num_predict`` stops mid-token, and a truncated object
    is not an object: strict parsing returns nothing at all. That is a bad trade
    for this pipeline, where the last thing an organizer writes is its fourth
    subsection and the first thing is its first. Losing the tail costs one
    subsection; losing the object costs the outline, and the section is then
    written as a single untitled block.

    So the prefix is closed off at the last point where the structure was
    consistent -- after a completed nested value, or before the comma that was
    going to introduce the next one -- and the open brackets are closed.
    """
    start = content.find("{")
    if start < 0:
        return None
    stack: list[str] = []
    in_string = escaped = False
    safe: tuple[int, tuple[str, ...]] | None = None
    for index in range(start, len(content)):
        character = content[index]
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character in "{[":
            stack.append("}" if character == "{" else "]")
        elif character in "}]":
            if not stack or stack[-1] != character:
                return None
            stack.pop()
            if not stack:
                # The object was complete after all; strict parsing had it.
                return None
            safe = (index + 1, tuple(stack))
        elif character == "," and stack:
            safe = (index, tuple(stack))
    if safe is None:
        return None
    cut, open_brackets = safe
    try:
        value = json.loads(content[start:cut] + "".join(reversed(open_brackets)))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def extract_json_object(content: str, *, salvage: bool = False) -> dict[str, Any] | None:
    """Return the first complete JSON object in ``content``.

    Small local models routinely wrap JSON in prose or a code fence even when
    asked not to, so a strict ``json.loads`` of the whole response throws away
    otherwise valid answers.

    Scanning inward has a failure mode of its own once responses get long
    enough to truncate. A cut-off outline does not decode, but its first
    subsection does, so this happily returned one subsection object as if it
    were the whole answer -- an outline with no `subsections` key, which reads
    downstream as "the organizer produced nothing" and writes the section as a
    single untitled block. With ``salvage`` set, a candidate that fails to
    decode is repaired in place before the scan moves inward, so an outer object
    that lost its tail still beats a complete fragment from inside it.
    """
    decoder = json.JSONDecoder()
    for index, character in enumerate(content):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(content[index:])
        except json.JSONDecodeError:
            if salvage:
                repaired = salvage_json_object(content[index:])
                if repaired is not None:
                    return repaired
            continue
        if isinstance(value, dict):
            return value
    return None


def _answers(value: dict[str, Any], schema: dict[str, Any]) -> bool:
    """Does this object carry the keys the schema asked for?

    Used to tell a real answer from a fragment scanned out of the middle of a
    truncated one. A fragment satisfies ``isinstance(value, dict)`` and nothing
    else, and passing it on is how a subsection object once stood in for a whole
    outline.
    """
    required = [key for key in (schema.get("required") or []) if isinstance(key, str)]
    return not required or any(key in value for key in required)


def _options(
    temperature: float, num_ctx: int, num_predict: int, seed: int | None
) -> dict[str, Any]:
    """Ollama sampling options.

    ``seed`` is omitted rather than passed as null when unset, because Ollama
    reads its presence as a request for deterministic sampling. Setting it makes
    a run reproducible, which is what turns "the writer dropped a figure" from
    an anecdote into something that can be re-observed.
    """
    options: dict[str, Any] = {
        "temperature": temperature,
        "num_ctx": num_ctx,
        "num_predict": num_predict,
    }
    if seed is not None:
        options["seed"] = int(seed)
    return options


class LocalLLM:
    """Thin, retrying wrapper over the local Ollama chat endpoint."""

    def __init__(
        self,
        *,
        host: str,
        request_timeout: int = 900,
        context_window: int = 32768,
        keep_alive: str = "30m",
        attempts: int = 3,
    ) -> None:
        self.host = host
        self.context_window = context_window
        self.keep_alive = keep_alive
        self.attempts = max(1, attempts)
        self._client = Client(host=host, timeout=request_timeout)
        self._supports_think: dict[str, bool] = {}
        self.call_count = 0
        # Responses recovered from a truncated object. Nonzero means num_predict
        # is too tight for the role, and an outline lost its tail.
        self.salvaged_json_count = 0
        # Where the wall clock went, by the job the call was doing. A report is
        # forty-odd calls of five different shapes and nothing recorded which of
        # them the time belonged to, so "the metadata stage is 7m45s" was a
        # stopwatch observation that could not be reproduced from the artifacts.
        # Seconds are measured around the whole call including its retries and
        # backoff, because that is what the run actually waited for.
        self.seconds_by_role: dict[str, float] = defaultdict(float)
        self.calls_by_role: dict[str, int] = defaultdict(int)
        # Attempts beyond the first. `structured` silently makes up to
        # `llm.attempts` full calls when a response decodes but does not answer
        # the schema, so a role that retries habitually pays double or triple
        # with nothing in any artifact saying so.
        self.retry_count = 0
        self.retries_by_role: dict[str, int] = defaultdict(int)

    def _record(self, role: str, started: float, attempts_used: int) -> None:
        name = role or "unattributed"
        self.seconds_by_role[name] += time.perf_counter() - started
        self.calls_by_role[name] += 1
        retries = max(0, attempts_used - 1)
        self.retry_count += retries
        self.retries_by_role[name] += retries

    def usage(self) -> dict[str, Any]:
        """What this client has cost so far, by role.

        Cumulative over the client's life, which is a whole bulk run. A caller
        that wants one report's share takes the difference across it -- see
        `ReportBuilder.build`.
        """
        return {
            "calls": self.call_count,
            "salvaged_json_responses": self.salvaged_json_count,
            "retries": self.retry_count,
            "calls_by_role": dict(self.calls_by_role),
            "seconds_by_role": {
                role: round(seconds, 3) for role, seconds in self.seconds_by_role.items()
            },
            "retries_by_role": dict(self.retries_by_role),
        }

    @classmethod
    def from_config(cls, config) -> "LocalLLM":
        return cls(
            host=config.get("llm.host", "http://localhost:11434"),
            request_timeout=int(config.get("llm.request_timeout", 900)),
            context_window=int(config.get("llm.context_window", 32768)),
            keep_alive=str(config.get("llm.keep_alive", "30m")),
            attempts=int(config.get("llm.attempts", 3)),
        )

    def _chat(
        self,
        model: str,
        prompt: str,
        *,
        system: str | None,
        options: dict[str, Any],
        response_format: Any | None,
    ) -> str:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "options": options,
            "keep_alive": self.keep_alive,
        }
        if response_format is not None:
            kwargs["format"] = response_format
        if self._supports_think.get(model, True):
            kwargs["think"] = False

        try:
            response = self._client.chat(**kwargs)
        except Exception as exc:  # noqa: BLE001 - surface any transport/model error
            if "think" in str(exc).lower() and self._supports_think.get(model, True):
                # Non-reasoning models reject the parameter outright; remember
                # that for the rest of the run instead of paying the retry again.
                self._supports_think[model] = False
                kwargs.pop("think", None)
                response = self._client.chat(**kwargs)
            else:
                raise
        self.call_count += 1
        message = response.get("message") if isinstance(response, dict) else response.message
        content = message.get("content") if isinstance(message, dict) else message.content
        return content or ""

    def complete(
        self,
        model: str,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.2,
        num_predict: int = 1024,
        num_ctx: int | None = None,
        seed: int | None = None,
        role: str = "",
    ) -> str:
        """Free-text generation."""
        options = _options(temperature, num_ctx or self.context_window, num_predict, seed)
        last: Exception | None = None
        started = time.perf_counter()
        used = 0
        try:
            for attempt in range(1, self.attempts + 1):
                used = attempt
                try:
                    text = self._chat(
                        model, prompt, system=system, options=options, response_format=None
                    )
                    if text.strip():
                        return text.strip()
                    last = ModelError("empty response")
                except Exception as exc:  # noqa: BLE001
                    last = exc
                if attempt < self.attempts:
                    time.sleep(2 * attempt)
            raise ModelError(
                f"{model} produced no usable text after {self.attempts} attempts: {last}"
            )
        finally:
            self._record(role, started, used)

    def structured(
        self,
        model: str,
        prompt: str,
        schema: dict[str, Any],
        *,
        system: str | None = None,
        temperature: float = 0.2,
        num_predict: int = 1024,
        num_ctx: int | None = None,
        seed: int | None = None,
        default: dict[str, Any] | None = None,
        role: str = "",
    ) -> dict[str, Any]:
        """JSON generation constrained by ``schema``.

        Returns ``default`` rather than raising when a model cannot produce
        valid JSON, so one uncooperative planner call degrades a section instead
        of aborting a whole report. Callers that cannot proceed without a result
        pass ``default=None``.
        """
        options = _options(temperature, num_ctx or self.context_window, num_predict, seed)
        last: Exception | None = None
        # The best object seen so far that decoded but did not carry the keys the
        # schema asked for. Held rather than returned, because another attempt
        # may produce one that does -- and returning it immediately is what used
        # to make `_answers` decorative: a dosing pass that answered with a
        # single bare entry instead of the list it was asked for was accepted on
        # the first try, and the whole pass silently produced nothing.
        fallback: dict[str, Any] | None = None
        started = time.perf_counter()
        used = 0
        try:
            for attempt in range(1, self.attempts + 1):
                used = attempt
                try:
                    text = self._chat(
                        model, prompt, system=system, options=options, response_format=schema
                    )
                    parsed = extract_json_object(text)
                    if parsed is not None and _answers(parsed, schema):
                        return parsed
                    if parsed is not None and fallback is None:
                        fallback = parsed
                    # A response that neither decoded nor carried the keys the
                    # schema asked for has most likely been cut off. Repairing it
                    # is better than the empty default, but a fresh attempt that
                    # fits is better than either, so this waits until the retries
                    # are spent.
                    if attempt == self.attempts:
                        repaired = extract_json_object(text, salvage=True)
                        if repaired is not None and repaired is not parsed:
                            self.salvaged_json_count += 1
                            return repaired
                    last = ModelError(f"no JSON object in response: {text[:200]!r}")
                except Exception as exc:  # noqa: BLE001
                    last = exc
                if attempt < self.attempts:
                    time.sleep(2 * attempt)
            if fallback is not None:
                return fallback
            if default is not None:
                return default
            raise ModelError(
                f"{model} produced no valid JSON after {self.attempts} attempts: {last}"
            )
        finally:
            self._record(role, started, used)

    def available_models(self) -> list[str]:
        try:
            listing = self._client.list()
        except Exception:  # noqa: BLE001
            return []
        models = listing.get("models") if isinstance(listing, dict) else listing.models
        names: list[str] = []
        for item in models or []:
            name = item.get("model") or item.get("name") if isinstance(item, dict) else getattr(item, "model", None)
            if name:
                names.append(str(name))
        return names

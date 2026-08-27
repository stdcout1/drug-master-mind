"""Ollama access for every generative role in the pipeline.

One :class:`LocalLLM` is shared by the planner, coverage checker, organizer, and
writer so the underlying HTTP connection and any loaded model stay warm across
sections and across drugs in a batch run.
"""

from __future__ import annotations

import json
import time
from typing import Any

from ollama import Client


class ModelError(RuntimeError):
    """A local model failed to produce usable output."""


def extract_json_object(content: str) -> dict[str, Any] | None:
    """Return the first complete JSON object in ``content``.

    Small local models routinely wrap JSON in prose or a code fence even when
    asked not to, so a strict ``json.loads`` of the whole response throws away
    otherwise valid answers.
    """
    decoder = json.JSONDecoder()
    for index, character in enumerate(content):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(content[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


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
    ) -> str:
        """Free-text generation."""
        options = {
            "temperature": temperature,
            "num_ctx": num_ctx or self.context_window,
            "num_predict": num_predict,
        }
        last: Exception | None = None
        for attempt in range(1, self.attempts + 1):
            try:
                text = self._chat(model, prompt, system=system, options=options, response_format=None)
                if text.strip():
                    return text.strip()
                last = ModelError("empty response")
            except Exception as exc:  # noqa: BLE001
                last = exc
            if attempt < self.attempts:
                time.sleep(2 * attempt)
        raise ModelError(f"{model} produced no usable text after {self.attempts} attempts: {last}")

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
        default: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """JSON generation constrained by ``schema``.

        Returns ``default`` rather than raising when a model cannot produce
        valid JSON, so one uncooperative planner call degrades a section instead
        of aborting a whole report. Callers that cannot proceed without a result
        pass ``default=None``.
        """
        options = {
            "temperature": temperature,
            "num_ctx": num_ctx or self.context_window,
            "num_predict": num_predict,
        }
        last: Exception | None = None
        for attempt in range(1, self.attempts + 1):
            try:
                text = self._chat(model, prompt, system=system, options=options, response_format=schema)
                parsed = extract_json_object(text)
                if parsed is not None:
                    return parsed
                last = ModelError(f"no JSON object in response: {text[:200]!r}")
            except Exception as exc:  # noqa: BLE001
                last = exc
            if attempt < self.attempts:
                time.sleep(2 * attempt)
        if default is not None:
            return default
        raise ModelError(f"{model} produced no valid JSON after {self.attempts} attempts: {last}")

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

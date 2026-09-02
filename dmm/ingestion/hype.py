"""HyPE: hypothetical questions as a second retrieval representation of a fact.

A query and a fact are written by different people for different reasons. A
reader asks "does this raise blood pressure"; the corpus says "the TRAN-MR
phenotype presents with fluid retention". Both embeddings are fine and they do
not meet. HyPE closes that gap from the other side: at indexing time a small
model writes the questions a fact could answer, those questions are embedded,
and a query that matches one of them reaches the fact behind it.

Three rules make this safe.

**The question is never evidence.** A HyPE point stores its ``parent_fact_id``
and the retriever records a hit against that fact with no payload and no text,
so the real fact is fetched from the fact store like any other lexical-only hit.
Nothing downstream can be shown the question: not a prompt, not a dossier
record, not a grounding span. A generated sentence entering the evidence stream
would be the one failure this whole repository is built to prevent.

**It is an additional channel, never a replacement.** BM25 over chunks and
facts, and dense search over chunks and facts, all still run exactly as before.
The questions live in their own Qdrant collection so the direct fact-dense
ranking is bit-for-bit what it was, which is what allows the channel's
contribution to be measured rather than assumed.

**Generation is opt-in and cached, like fact extraction.** One model call per
fact is a corpus-scale job, and `facts.enabled` defaults to false for exactly
this reason: a command whose job is "add these transcripts" must never be able
to start hours of GPU on its own. The cache is keyed by fact id -- itself a
content hash of the chunk and the statement -- plus the model, the question
count and ``hype.prompt_version``. Nothing else invalidates it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from dmm.models.ollama_client import LocalLLM, ModelError

QUESTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["questions"],
}

HYPE_SYSTEM = (
    "You write the questions a single factual statement answers. You never add "
    "information the statement does not contain and you never answer anything."
)

HYPE_PROMPT = """Write the questions this statement answers, as somebody looking for this \
information would type them into a search box.

STATEMENT:
{fact}

{entities}Rules:
- Write {count} questions, each phrased differently from the others.
- Every question must be answered by the statement above and by nothing else you know.
- Vary the wording: use the technical term in one and the everyday term in another, since the \
person searching may know either.
- Name the substance, hormone, marker or organ the statement is about, rather than writing "it" \
or "this compound".
- Ask about what the statement says. Do not ask about causes, mechanisms, doses or comparisons \
the statement does not mention.
- Keep each question under fifteen words.
- Do not answer any of them.

Return JSON: {{"questions": ["...", "..."]}}"""


def question_identifier(fact_id: str, index: int) -> str:
    """Stable id for one question of one fact.

    Derived rather than hashed from the text, so regenerating with the same
    prompt version overwrites in place instead of accumulating a second copy.
    """
    return f"{fact_id}:hype:{index}"


@dataclass
class Question:
    question_id: str
    parent_fact_id: str
    question: str
    source_id: str = ""
    chunk_id: str = ""
    prompt_version: int = 1

    def payload(self) -> dict[str, Any]:
        return {
            "kind": "hype",
            "question_id": self.question_id,
            # The only field retrieval reads. A hit resolves through this to the
            # real fact; the question text below is stored for inspection and is
            # never rendered into a prompt.
            "parent_fact_id": self.parent_fact_id,
            "question": self.question,
            "source_id": self.source_id,
            "chunk_id": self.chunk_id,
            "prompt_version": self.prompt_version,
        }


@dataclass
class HypeStats:
    facts_seen: int = 0
    facts_generated: int = 0
    facts_cached: int = 0
    questions: int = 0
    questions_indexed: int = 0
    failures: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "facts_seen": self.facts_seen,
            "facts_generated": self.facts_generated,
            "facts_cached": self.facts_cached,
            "questions": self.questions,
            "questions_indexed": self.questions_indexed,
            "failures": self.failures,
            "errors": self.errors[:10],
        }


class HypeCache:
    """Per-source JSON cache keyed by fact id, model, and prompt version.

    The same shape as ``FactCache`` and for the same reasons: fact ids are
    content hashes, so an edited passage misses the cache only for the facts
    that actually changed, and a killed run resumes rather than restarting.
    """

    def __init__(
        self, directory: Path, *, model: str, prompt_version: int, questions_per_fact: int
    ) -> None:
        self.directory = directory
        self.model = model
        self.prompt_version = prompt_version
        self.questions_per_fact = questions_per_fact
        self._loaded: dict[str, dict[str, Any]] = {}

    def _path(self, source_id: str) -> Path:
        safe = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in (source_id or "unsourced")
        )
        return self.directory / f"{safe}.json"

    def _document(self, source_id: str) -> dict[str, Any]:
        if source_id in self._loaded:
            return self._loaded[source_id]
        path = self._path(source_id)
        document: dict[str, Any] = {
            "model": self.model,
            "prompt_version": self.prompt_version,
            "questions_per_fact": self.questions_per_fact,
            "facts": {},
        }
        if path.is_file():
            try:
                stored = json.loads(path.read_text(encoding="utf-8"))
                if (
                    stored.get("model") == self.model
                    and stored.get("prompt_version") == self.prompt_version
                    and stored.get("questions_per_fact") == self.questions_per_fact
                    and isinstance(stored.get("facts"), dict)
                ):
                    document = stored
            except (OSError, json.JSONDecodeError):
                pass
        self._loaded[source_id] = document
        return document

    def get(self, source_id: str, fact_id: str) -> list[str] | None:
        return self._document(source_id)["facts"].get(fact_id)

    def put(self, source_id: str, fact_id: str, questions: list[str]) -> None:
        self._document(source_id)["facts"][fact_id] = questions

    def flush(self) -> None:
        if not self._loaded:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        for source_id, document in self._loaded.items():
            path = self._path(source_id)
            temp = path.with_suffix(".json.tmp")
            temp.write_text(
                json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
            )
            temp.replace(path)
        self._loaded.clear()


class HypeGenerator:
    """One model call per fact, returning the questions it answers."""

    def __init__(
        self,
        llm: LocalLLM,
        *,
        model: str,
        cache: HypeCache,
        questions_per_fact: int = 4,
        num_predict: int = 512,
    ) -> None:
        self.llm = llm
        self.model = model
        self.cache = cache
        self.questions_per_fact = max(1, questions_per_fact)
        self.num_predict = num_predict
        self.generated_count = 0
        self.cache_hit_count = 0
        self.failure_count = 0

    def _call(self, statement: str, entities: Sequence[str]) -> list[str]:
        named = ", ".join(entities[:6])
        prompt = HYPE_PROMPT.format(
            fact=statement,
            count=self.questions_per_fact,
            entities=f"THE STATEMENT IS ABOUT: {named}\n\n" if named else "",
        )
        try:
            result = self.llm.structured(
                self.model,
                prompt,
                QUESTION_SCHEMA,
                system=HYPE_SYSTEM,
                temperature=0.3,
                num_predict=self.num_predict,
                default={"questions": []},
                role="hype",
            )
        except ModelError:
            self.failure_count += 1
            return []
        raw = result.get("questions")
        if not isinstance(raw, list):
            return []
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in raw:
            question = " ".join(str(item).split())
            # A question is a question. An answer that arrived here would be a
            # generated *claim*, and the point of this whole module is that no
            # generated claim reaches the evidence stream -- so the shape is
            # checked rather than trusted.
            if len(question) < 12 or not question.endswith("?"):
                continue
            key = question.lower()
            if key in seen:
                continue
            seen.add(key)
            cleaned.append(question)
            if len(cleaned) >= self.questions_per_fact:
                break
        return cleaned

    def questions_for(self, fact: Mapping[str, Any]) -> list[str]:
        fact_id = str(fact.get("fact_id") or "")
        source_id = str(fact.get("source_id") or "")
        cached = self.cache.get(source_id, fact_id)
        if cached is not None:
            self.cache_hit_count += 1
            return list(cached)
        entities = fact.get("entities")
        questions = self._call(
            str(fact.get("text") or ""),
            [str(item) for item in entities] if isinstance(entities, list) else [],
        )
        self.cache.put(source_id, fact_id, questions)
        self.generated_count += len(questions)
        return questions


def questions_from(fact: Mapping[str, Any], questions: Sequence[str], version: int) -> list[Question]:
    fact_id = str(fact.get("fact_id") or "")
    return [
        Question(
            question_id=question_identifier(fact_id, index),
            parent_fact_id=fact_id,
            question=question,
            source_id=str(fact.get("source_id") or ""),
            chunk_id=str(fact.get("chunk_id") or ""),
            prompt_version=version,
        )
        for index, question in enumerate(questions)
    ]

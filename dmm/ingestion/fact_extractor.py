"""Atomic fact extraction from transcript chunks.

A chunk is a paragraph of speech; a fact is one claim. Splitting them apart
makes an individual claim retrievable on its own terms, so a passage that
mentions IGF-1 once in the middle of a discussion about something else can still
be found by a query about IGF-1.

Facts never replace chunks. Both are indexed, both are retrievable, and every
fact carries the chunk ID, timestamps, and original spoken text it came from, so
nothing here severs the link back to the transcript.

Extraction is deliberately biased toward over-extraction: a redundant fact costs
a little retrieval noise, a dropped fact is silently unrecoverable.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from dmm.ingestion.chunker import Chunk
from dmm.models.ollama_client import LocalLLM, ModelError

FACT_CATEGORIES = [
    "mechanism",
    "effect",
    "adverse_effect",
    "pharmacokinetics",
    "dosing_practice",
    "interaction",
    "monitoring",
    "population",
    "comparison",
    "practice",
    "other",
]

FACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "fact": {"type": "string"},
                    "entities": {"type": "array", "items": {"type": "string"}},
                    "category": {"type": "string", "enum": FACT_CATEGORIES},
                    "qualifier": {"type": "string"},
                },
                "required": ["fact"],
            },
        }
    },
    "required": ["facts"],
}

EXTRACTION_SYSTEM = (
    "You extract atomic factual claims from spoken transcripts about drugs, "
    "hormones, supplements, and performance-enhancing substances. You never add "
    "information that is not in the passage and you never merge separate claims."
)

EXTRACTION_PROMPT = """Extract every medically, pharmacologically, physiologically, or practically \
meaningful claim stated in the passage below.

Rules:
- One claim per entry. Split compound statements into separate facts.
- Preserve numerical values, doses, concentrations, ratios, and units exactly as stated.
- Preserve duration, frequency, and timing.
- Preserve the population or context the claim applies to (e.g. "in men on TRT", "in untrained subjects").
- Preserve conditions, exceptions, and comparisons ("more than", "unlike", "only when").
- Preserve causal relationships and the direction of an effect.
- Preserve uncertainty exactly: "may", "some people", "I think", "reportedly", "studies suggest".
  Put the hedging language in the fact itself; do not upgrade it to a certainty.
- If the speaker attributes a claim to someone else or to a study, keep that attribution.
- Extract claims even when they seem minor, incidental, or off the passage's main topic.
- Do not write summaries. "The speaker discusses side effects" is not a fact.
- Do not include claims the passage does not state.
- Write each fact so it stands alone: replace pronouns with the substance or entity named nearby.
- Return at most {max_facts} facts.

`entities` lists the substances, hormones, biomarkers, organs, or outcomes the fact concerns.
`category` is one of: {categories}.
`qualifier` records any hedge, condition, or limitation attached to the claim; use "" when there is none.

CONTEXT BEFORE (for resolving pronouns only, do not extract from it):
{context_before}

PASSAGE:
{passage}

Return JSON: {{"facts": [{{"fact": "...", "entities": ["..."], "category": "...", "qualifier": "..."}}]}}"""


def fact_identifier(chunk_id: str, statement: str) -> str:
    normalized = " ".join(statement.lower().split())
    return hashlib.sha256(f"f1|{chunk_id}|{normalized}".encode("utf-8")).hexdigest()[:24]


@dataclass
class Fact:
    fact_id: str
    chunk_id: str
    source_id: str
    statement: str
    entities: list[str] = field(default_factory=list)
    category: str = "other"
    qualifier: str = ""
    provenance: dict[str, Any] = field(default_factory=dict)

    def payload(self) -> dict[str, Any]:
        return {
            "kind": "fact",
            "fact_id": self.fact_id,
            "chunk_id": self.chunk_id,
            "source_id": self.source_id,
            "text": self.statement,
            "entities": self.entities,
            "category": self.category,
            "qualifier": self.qualifier,
            **self.provenance,
        }


# Positional keys that only some source types carry. Copied when present rather
# than defaulted, so a catalog fact does not claim a timestamp of 00:00:00.
OPTIONAL_PROVENANCE = (
    "segment_start_id",
    "segment_end_id",
    "start_seconds",
    "end_seconds",
    "timestamp_start",
    "timestamp_end",
    "heading",
    "heading_path",
    "field",
    "channel",
)


def _provenance(chunk: Chunk) -> dict[str, Any]:
    payload = chunk.payload()
    record: dict[str, Any] = {
        "source_text": payload["text"],
        "context": (payload["context_before"] + " " + payload["context_after"]).strip(),
        "locator": payload.get("locator", ""),
        "source_type": payload.get("source_type", ""),
        "title": payload.get("title", ""),
        "url": payload.get("url", ""),
        "source_path": payload.get("source_path", ""),
        "source_sha256": payload.get("source_sha256", ""),
    }
    for key in OPTIONAL_PROVENANCE:
        if payload.get(key) not in (None, ""):
            record[key] = payload[key]
    return record


def facts_from_cached(chunk: Chunk, cached: list[dict[str, Any]]) -> list[Fact]:
    """Build Fact records from cached statements plus the chunk's live provenance.

    Provenance is rebuilt from the chunk on every call rather than stored in the
    cache, so a change to what a chunk carries can be applied to already-extracted
    facts without paying for extraction again.
    """
    provenance = _provenance(chunk)
    facts: list[Fact] = []
    for item in cached:
        statement = item["fact"]
        facts.append(
            Fact(
                fact_id=fact_identifier(chunk.chunk_id, statement),
                chunk_id=chunk.chunk_id,
                source_id=chunk.source_id,
                statement=statement,
                entities=item.get("entities", []),
                category=item.get("category", "other"),
                qualifier=item.get("qualifier", ""),
                provenance=provenance,
            )
        )
    return facts


class FactCache:
    """Per-video JSON cache keyed by chunk ID, model, and prompt version.

    Chunk IDs are content hashes, so an edited transcript simply misses the
    cache for the chunks that actually changed.
    """

    def __init__(self, directory: Path, *, model: str, prompt_version: int) -> None:
        self.directory = directory
        self.model = model
        self.prompt_version = prompt_version
        self._loaded: dict[str, dict[str, Any]] = {}

    def _path(self, source_id: str) -> Path:
        safe = "".join(character if character.isalnum() or character in "-_" else "_" for character in source_id)
        return self.directory / f"{safe}.json"

    def _document(self, source_id: str) -> dict[str, Any]:
        if source_id in self._loaded:
            return self._loaded[source_id]
        path = self._path(source_id)
        document: dict[str, Any] = {"model": self.model, "prompt_version": self.prompt_version, "chunks": {}}
        if path.is_file():
            try:
                stored = json.loads(path.read_text(encoding="utf-8"))
                if (
                    stored.get("model") == self.model
                    and stored.get("prompt_version") == self.prompt_version
                    and isinstance(stored.get("chunks"), dict)
                ):
                    document = stored
            except (OSError, json.JSONDecodeError):
                pass
        self._loaded[source_id] = document
        return document

    def get(self, source_id: str, chunk_id: str) -> list[dict[str, Any]] | None:
        return self._document(source_id)["chunks"].get(chunk_id)

    def put(self, source_id: str, chunk_id: str, facts: list[dict[str, Any]]) -> None:
        self._document(source_id)["chunks"][chunk_id] = facts

    def flush(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        for source_id, document in self._loaded.items():
            path = self._path(source_id)
            temp = path.with_suffix(".json.tmp")
            temp.write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            temp.replace(path)
        self._loaded.clear()


class FactExtractor:
    def __init__(
        self,
        llm: LocalLLM,
        *,
        model: str,
        cache: FactCache,
        max_facts_per_chunk: int = 16,
        num_predict: int = 2048,
    ) -> None:
        self.llm = llm
        self.model = model
        self.cache = cache
        self.max_facts_per_chunk = max_facts_per_chunk
        self.num_predict = num_predict
        self.extracted_count = 0
        self.cache_hit_count = 0
        self.failure_count = 0

    def _call(self, chunk: Chunk) -> list[dict[str, Any]]:
        prompt = EXTRACTION_PROMPT.format(
            max_facts=self.max_facts_per_chunk,
            categories=", ".join(FACT_CATEGORIES),
            context_before=chunk.context_before or "(none)",
            passage=chunk.text,
        )
        try:
            result = self.llm.structured(
                self.model,
                prompt,
                FACT_SCHEMA,
                system=EXTRACTION_SYSTEM,
                temperature=0.1,
                num_predict=self.num_predict,
                default={"facts": []},
                role="fact_extraction",
            )
        except ModelError:
            self.failure_count += 1
            return []
        raw = result.get("facts")
        if not isinstance(raw, list):
            return []

        cleaned: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in raw[: self.max_facts_per_chunk]:
            if not isinstance(item, dict):
                continue
            statement = " ".join(str(item.get("fact", "")).split())
            if len(statement) < 12:
                continue
            key = statement.lower()
            if key in seen:
                continue
            seen.add(key)
            entities = item.get("entities")
            category = str(item.get("category") or "other")
            cleaned.append(
                {
                    "fact": statement,
                    "entities": [
                        " ".join(str(entity).split())
                        for entity in (entities if isinstance(entities, list) else [])
                        if str(entity).strip()
                    ][:10],
                    "category": category if category in FACT_CATEGORIES else "other",
                    "qualifier": " ".join(str(item.get("qualifier", "")).split())[:300],
                }
            )
        return cleaned

    def extract(self, chunk: Chunk) -> list[Fact]:
        cached = self.cache.get(chunk.source_id, chunk.chunk_id)
        if cached is None:
            cached = self._call(chunk)
            self.cache.put(chunk.source_id, chunk.chunk_id, cached)
            self.extracted_count += len(cached)
        else:
            self.cache_hit_count += 1

        return facts_from_cached(chunk, cached)

    def extract_many(self, chunks: Sequence[Chunk]) -> list[Fact]:
        facts: list[Fact] = []
        for chunk in chunks:
            facts.extend(self.extract(chunk))
        return facts

"""Hybrid retrieval tuned for recall.

The failure this is built to avoid is the naive pattern: one query, one
embedding, top-5 chunks, straight to the writer. A report section may depend on
a dozen passages scattered across 150 hours of transcripts, several of which no
single query phrasing will surface.

So every section runs many queries, each query runs several retrieval channels,
and the union is fused rather than truncated:

* dense vector search over chunks and over atomic facts (paraphrase, concepts);
* BM25 over chunks and facts (exact identifiers: IGF-1, AMPK, hematocrit);
* an entity channel that pulls passages naming the drug or one of its aliases.

Results are combined with reciprocal rank fusion, so a passage found by five
different queries outranks one found by a single query at rank 1. Retrieving
some irrelevant material is an acceptable price; silently missing a relevant
passage is not.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Collection, Sequence

from dmm.models.embeddings import Embedder
from dmm.retrieval.bm25 import BM25Index
from dmm.retrieval.store import VectorStore

# Provenance keys that exist only for a given source type.
TYPE_PROVENANCE: dict[str, tuple[str, ...]] = {
    "transcript": ("timestamp_start", "timestamp_end", "start_seconds", "end_seconds",
                   "segment_start_id", "segment_end_id", "channel", "upload_date"),
    "wiki": ("wiki_path", "heading", "heading_path", "revision_date", "revision_id",
             "page_references"),
    "catalog": ("slug", "catalog_id", "category", "subcategory", "field", "variant_of"),
    "catalog_stack": ("slug", "stack_category", "paragraph_index"),
}

# Emitted for facts regardless of the source they were extracted from.
FACT_PROVENANCE: tuple[str, ...] = ("category", "qualifier", "entities")

DEFAULT_CHANNEL_WEIGHTS = {
    "chunk_dense": 1.0,
    "chunk_lexical": 1.0,
    "fact_dense": 0.9,
    "fact_lexical": 0.9,
    "entity": 0.5,
}


@dataclass
class Evidence:
    """One retrieved item with the provenance needed to trace it back."""

    doc_id: str
    kind: str
    text: str
    score: float = 0.0
    matched_queries: list[str] = field(default_factory=list)
    channels: list[str] = field(default_factory=list)
    payload: dict[str, Any] = field(default_factory=dict)
    label: str = ""

    @property
    def source_id(self) -> str:
        return str(self.payload.get("source_id") or self.payload.get("video_id") or "")

    def provenance(self) -> dict[str, Any]:
        """Everything needed to trace this item back to its source.

        Always-present keys come first so consumers never branch; type-specific
        keys are emitted only when the source actually has them, which is what
        keeps a catalog record from carrying an empty timestamp and a transcript
        from carrying an empty heading path.
        """
        payload = self.payload
        record: dict[str, Any] = {
            "evidence_id": self.label,
            "kind": self.kind,
            "doc_id": self.doc_id,
            "text": self.text,
            "source_id": self.source_id,
            "source_type": payload.get("source_type", ""),
            "locator": payload.get("locator", ""),
            "chunk_id": payload.get("chunk_id"),
            "source_text": payload.get("source_text") or payload.get("text"),
            "context": payload.get("context")
            or " ".join(
                part
                for part in (
                    payload.get("context_before", ""),
                    payload.get("context_after", ""),
                )
                if part
            ).strip(),
            "title": payload.get("title"),
            "url": payload.get("url"),
            "source_path": payload.get("source_path") or payload.get("transcript_path"),
            "source_sha256": payload.get("source_sha256") or payload.get("transcript_sha256"),
        }
        for key in TYPE_PROVENANCE.get(str(payload.get("source_type", "")), ()) + FACT_PROVENANCE:
            value = payload.get(key)
            if value not in (None, "", [], {}):
                record[key] = value
        record["matched_queries"] = self.matched_queries
        record["channels"] = self.channels
        record["score"] = round(self.score, 6)
        return record

    def digest(self, limit: int = 220) -> str:
        text = self.text if len(self.text) <= limit else self.text[: limit - 1].rstrip() + "…"
        return f"[{self.label}] {text}"


@dataclass
class RetrievalRun:
    queries: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    per_query_counts: dict[str, int] = field(default_factory=dict)
    channel_counts: dict[str, int] = field(default_factory=dict)
    candidates_before_truncation: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "queries": self.queries,
            "candidates_before_truncation": self.candidates_before_truncation,
            "returned": len(self.evidence),
            "per_query_hit_counts": self.per_query_counts,
            "channel_hit_counts": self.channel_counts,
            "evidence": [item.provenance() for item in self.evidence],
        }


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


class HybridRetriever:
    def __init__(
        self,
        *,
        embedder: Embedder,
        chunk_store: VectorStore,
        fact_store: VectorStore | None,
        chunk_index: BM25Index | None,
        fact_index: BM25Index | None,
        config,
    ) -> None:
        self.embedder = embedder
        self.chunk_store = chunk_store
        self.fact_store = fact_store
        self.chunk_index = chunk_index
        self.fact_index = fact_index
        self.config = config
        self.weights = {
            **DEFAULT_CHANNEL_WEIGHTS,
            **(config.get("retrieval.channel_weights") or {}),
        }
        self.fusion_k = int(config.get("retrieval.fusion_k", 60))
        self.entity_boost = float(config.get("retrieval.entity_boost", 0.35))
        self.reused_penalty = float(config.get("retrieval.reused_evidence_penalty", 0.5))

    # -- channels ---------------------------------------------------------
    def _dense(self, store: VectorStore | None, vector: Sequence[float], top_k: int):
        if store is None or top_k <= 0:
            return []
        return store.search(vector, top_k)

    def _lexical(self, index: BM25Index | None, query: str, top_k: int):
        if index is None or top_k <= 0:
            return []
        return index.search(query, top_k)

    # -- main -------------------------------------------------------------
    def retrieve(
        self,
        queries: Sequence[str],
        *,
        aliases: Sequence[str] = (),
        limit: int | None = None,
        demote: Collection[str] = (),
    ) -> RetrievalRun:
        """Run every query across every channel and fuse the union.

        ``demote`` holds document IDs an earlier section already used. A corpus
        usually contains a few passages that outrank everything for any query
        about the compound — one long, thorough video — and without this they
        fill every section, producing nine variations on the same material.
        Demoted items are down-weighted rather than excluded, so a passage that
        genuinely belongs in two sections can still appear in both.
        """
        clean_queries = []
        seen_query: set[str] = set()
        for query in queries:
            normalized = _normalize(query)
            if normalized and normalized not in seen_query:
                seen_query.add(normalized)
                clean_queries.append(query.strip())
        if not clean_queries:
            return RetrievalRun()

        config = self.config
        dense_k = int(config.get("retrieval.dense_top_k", 12))
        lexical_k = int(config.get("retrieval.lexical_top_k", 12))
        fact_dense_k = int(config.get("retrieval.fact_dense_top_k", 10))
        fact_lexical_k = int(config.get("retrieval.fact_lexical_top_k", 10))
        entity_k = int(config.get("retrieval.entity_top_k", 8))
        final_k = limit if limit is not None else int(config.get("retrieval.final_rerank_k", 45))

        # One batched embedding call for every query in the section.
        vectors = self.embedder.embed_queries(clean_queries)

        scores: dict[tuple[str, str], float] = defaultdict(float)
        matched: dict[tuple[str, str], list[str]] = defaultdict(list)
        channels: dict[tuple[str, str], set[str]] = defaultdict(set)
        payloads: dict[tuple[str, str], dict[str, Any]] = {}
        texts: dict[tuple[str, str], str] = {}
        per_query: dict[str, int] = {}
        channel_counts: dict[str, int] = defaultdict(int)

        def record(kind: str, doc_id: str, rank: int, channel: str, query: str | None, payload=None, text=None):
            key = (kind, doc_id)
            scores[key] += self.weights.get(channel, 1.0) / (self.fusion_k + rank + 1)
            if query and query not in matched[key]:
                matched[key].append(query)
            channels[key].add(channel)
            channel_counts[channel] += 1
            if payload is not None and key not in payloads:
                payloads[key] = payload
            if text is not None and key not in texts:
                texts[key] = text

        for query, vector in zip(clean_queries, vectors):
            before = len(scores)
            for hit in self._dense(self.chunk_store, vector, dense_k):
                record("chunk", hit.doc_id, hit.rank, "chunk_dense", query, hit.payload, hit.payload.get("text"))
            for hit in self._dense(self.fact_store, vector, fact_dense_k):
                record("fact", hit.doc_id, hit.rank, "fact_dense", query, hit.payload, hit.payload.get("text"))
            for hit in self._lexical(self.chunk_index, query, lexical_k):
                record("chunk", hit.doc_id, hit.rank, "chunk_lexical", query)
            for hit in self._lexical(self.fact_index, query, fact_lexical_k):
                record("fact", hit.doc_id, hit.rank, "fact_lexical", query)
            per_query[query] = len(scores) - before

        # Entity channel: passages that name the compound, independent of how
        # any individual query happened to be phrased.
        alias_terms = [alias for alias in aliases if alias and alias.strip()]
        if alias_terms and entity_k > 0:
            if self.chunk_index is not None:
                for rank, doc_id in enumerate(self.chunk_index.documents_containing(alias_terms, entity_k)):
                    record("chunk", doc_id, rank, "entity", None)
            if self.fact_index is not None:
                for rank, doc_id in enumerate(self.fact_index.documents_containing(alias_terms, entity_k)):
                    record("fact", doc_id, rank, "entity", None)

        self._hydrate(payloads, texts, scores.keys())

        demoted = set(demote) if self.reused_penalty > 0 else set()
        alias_pattern = None
        if alias_terms:
            alias_pattern = re.compile(
                "|".join(rf"(?<![a-z0-9]){re.escape(alias.lower())}" for alias in alias_terms)
            )

        items: list[Evidence] = []
        for key, score in scores.items():
            kind, doc_id = key
            payload = payloads.get(key)
            if payload is None:
                # The point vanished from Qdrant since the lexical index was
                # built; skip rather than emit evidence without provenance.
                continue
            text = texts.get(key) or str(payload.get("text", ""))
            if not text.strip():
                continue
            if alias_pattern is not None and alias_pattern.search(text.lower()):
                score *= 1.0 + self.entity_boost
            if doc_id in demoted:
                score *= 1.0 - self.reused_penalty
            items.append(
                Evidence(
                    doc_id=doc_id,
                    kind=kind,
                    text=text,
                    score=score,
                    matched_queries=matched[key],
                    channels=sorted(channels[key]),
                    payload=payload,
                )
            )

        items.sort(key=lambda item: (-item.score, item.doc_id))
        deduped = self._deduplicate(items)
        run = RetrievalRun(
            queries=clean_queries,
            evidence=deduped[:final_k],
            per_query_counts=per_query,
            channel_counts=dict(channel_counts),
            candidates_before_truncation=len(items),
        )
        for position, item in enumerate(run.evidence, start=1):
            item.label = f"E{position}"
        return run

    # -- support ----------------------------------------------------------
    def _hydrate(self, payloads: dict, texts: dict, keys) -> None:
        """Fetch payloads for documents that only the lexical channels found."""
        missing_chunks = [doc for kind, doc in keys if kind == "chunk" and ("chunk", doc) not in payloads]
        missing_facts = [doc for kind, doc in keys if kind == "fact" and ("fact", doc) not in payloads]
        if missing_chunks:
            for doc_id, payload in self.chunk_store.fetch(missing_chunks).items():
                payloads[("chunk", doc_id)] = payload
                texts.setdefault(("chunk", doc_id), str(payload.get("text", "")))
        if missing_facts and self.fact_store is not None:
            for doc_id, payload in self.fact_store.fetch(missing_facts).items():
                payloads[("fact", doc_id)] = payload
                texts.setdefault(("fact", doc_id), str(payload.get("text", "")))

    def _deduplicate(self, items: list[Evidence]) -> list[Evidence]:
        """Drop exact and contained duplicates, keeping the higher-scoring copy.

        Chunks overlap by construction and facts extracted from neighbouring
        chunks restate one another, so a union across many queries carries real
        duplication. Only exact repeats and full containment are removed;
        anything looser risks discarding a genuinely distinct claim.
        """
        kept: list[Evidence] = []
        seen_text: set[str] = set()
        by_source: dict[str, list[str]] = defaultdict(list)
        for item in items:
            normalized = _normalize(item.text)
            if not normalized or normalized in seen_text:
                continue
            if item.kind == "chunk":
                contained = any(normalized in existing for existing in by_source[item.source_id])
                if contained:
                    continue
                by_source[item.source_id].append(normalized)
            seen_text.add(normalized)
            kept.append(item)
        return kept


def merge_runs(runs: Sequence[RetrievalRun], limit: int) -> RetrievalRun:
    """Union several retrieval passes (initial plus coverage rounds).

    Scores add across passes so a passage confirmed by a follow-up query rises,
    and query attribution is preserved for debugging.
    """
    merged: dict[tuple[str, str], Evidence] = {}
    queries: list[str] = []
    per_query: dict[str, int] = {}
    channel_counts: dict[str, int] = defaultdict(int)
    candidates = 0

    for run in runs:
        candidates += run.candidates_before_truncation
        for query in run.queries:
            if query not in queries:
                queries.append(query)
        per_query.update(run.per_query_counts)
        for channel, count in run.channel_counts.items():
            channel_counts[channel] += count
        for item in run.evidence:
            key = (item.kind, item.doc_id)
            existing = merged.get(key)
            if existing is None:
                merged[key] = Evidence(
                    doc_id=item.doc_id,
                    kind=item.kind,
                    text=item.text,
                    score=item.score,
                    matched_queries=list(item.matched_queries),
                    channels=list(item.channels),
                    payload=item.payload,
                )
            else:
                existing.score += item.score
                for query in item.matched_queries:
                    if query not in existing.matched_queries:
                        existing.matched_queries.append(query)
                for channel in item.channels:
                    if channel not in existing.channels:
                        existing.channels.append(channel)

    ordered = sorted(merged.values(), key=lambda item: (-item.score, item.doc_id))[:limit]
    for position, item in enumerate(ordered, start=1):
        item.label = f"E{position}"
    return RetrievalRun(
        queries=queries,
        evidence=ordered,
        per_query_counts=per_query,
        channel_counts=dict(channel_counts),
        candidates_before_truncation=candidates,
    )

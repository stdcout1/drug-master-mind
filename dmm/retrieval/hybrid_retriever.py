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

Two more are optional, absent unless their index has been generated, and each
named separately so its contribution can be counted rather than assumed: a
`hype` channel matching queries against hypothetical questions written about
facts, and a `graph` channel offering facts already linked to the risk domain
being explored. Both resolve to ordinary facts before anything downstream sees
them — in particular a generated question is never evidence, and the mechanism
that guarantees it is that the channel records a hit carrying no text at all.

Reciprocal rank fusion combines the channels *within* one query, which is what
RRF is for. Combining across queries is a separate decision, and summing there
was a mistake: a passage at rank 10 for forty queries scored thirty times a
passage at rank 1 for one, so the top of every section filled with whatever was
most generally about the compound and the specific answer to a specific question
never appeared. `select_evidence` allocates most of the budget across the
section's queries instead — one answer each — and fills the rest by summed
score, so consensus passages still lead. Retrieving some irrelevant material is
an acceptable price; silently missing a relevant passage is not.
"""

from __future__ import annotations

import re
from collections import defaultdict
from contextlib import contextmanager
from time import perf_counter
from dataclasses import dataclass, field
from typing import Any, Collection, Sequence

from dmm.models.embeddings import Embedder
from dmm.retrieval.bm25 import BM25Index
from dmm.retrieval.matrix_index import index_from_store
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

# The entity channel answers no particular query, so it gets a name of its own
# and a share of the span budget: passages that name the compound should not have
# to win a phrasing contest to be seen.
ENTITY_QUERY = "__entity__"

# The graph channel answers no particular query either. It offers facts already
# linked to the compound and to the risk domain being explored, which is a
# different question from "which passage does this phrasing rank", and it is
# named separately for the same reason the entity channel is: so its
# contribution is countable rather than folded into somebody else's score.
GRAPH_QUERY = "__graph__"

DEFAULT_CHANNEL_WEIGHTS = {
    "chunk_dense": 1.0,
    "chunk_lexical": 1.0,
    "fact_dense": 0.9,
    "fact_lexical": 0.9,
    "entity": 0.5,
    # A question written about a fact is a paraphrase of it, so a hit here is
    # weaker evidence of relevance than the fact's own embedding matching -- but
    # only slightly, because the whole point is that a question phrased the way a
    # reader would ask it matches a query the fact itself does not.
    "hype": 0.85,
    # Lowest of the channels on purpose. A graph link says the fact mentions a
    # concept this domain covers, which is a weaker claim than any of the
    # ranking channels make, and it is offered so the passage is *considered*.
    "graph": 0.5,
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
    def key(self) -> str:
        """Identity across passes. Chunks and facts have separate id spaces."""
        return f"{self.kind}:{self.doc_id}"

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
            # Both halves and the merged view. The merged one is what the
            # dossier has always carried; the halves are what a downstream stage
            # needs to render a chunk with the source text on either side of it,
            # and what makes this record enough to replay generation from.
            "context_before": payload.get("context_before", ""),
            "context_after": payload.get("context_after", ""),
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

    @classmethod
    def from_provenance(cls, record: dict[str, Any]) -> "Evidence":
        """Rebuild an item from a saved ``provenance()`` record.

        This is what makes a frozen replay possible: organizing and writing can
        be re-run over the exact evidence set a previous run selected, so a
        change to either stage is measured against a fixed input rather than
        against retrieval's own variation. Everything except the fields
        ``provenance()`` promotes to the top level goes back into the payload,
        so locators, timestamps and hashes survive the round trip.
        """
        payload = {
            key: value
            for key, value in record.items()
            if key not in {"evidence_id", "kind", "doc_id", "text", "matched_queries",
                           "channels", "score"}
        }
        payload.setdefault("text", record.get("source_text") or record.get("text", ""))
        item = cls(
            doc_id=str(record.get("doc_id", "")),
            kind=str(record.get("kind", "chunk")),
            text=str(record.get("text", "")),
            score=float(record.get("score", 0.0) or 0.0),
            matched_queries=list(record.get("matched_queries") or []),
            channels=list(record.get("channels") or []),
            payload=payload,
        )
        item.label = str(record.get("evidence_id", ""))
        return item

    def digest(self, limit: int = 220) -> str:
        text = self.text if len(self.text) <= limit else self.text[: limit - 1].rstrip() + "…"
        return f"[{self.label}] {text}"


@dataclass
class RetrievalRun:
    """One retrieval pass.

    ``evidence`` is the selected set. ``pool`` is the wider ranked candidate list
    the selection came from, and ``query_hits`` maps each query to the documents
    it ranked and how strongly. Both are carried so that a later pass can be
    merged with this one and the whole set re-allocated together — merging only
    the selected sets is what left the coverage rounds unable to contribute.
    """

    queries: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    pool: list[Evidence] = field(default_factory=list)
    query_hits: dict[str, dict[str, float]] = field(default_factory=dict)
    per_query_counts: dict[str, int] = field(default_factory=dict)
    channel_counts: dict[str, int] = field(default_factory=dict)
    candidates_before_truncation: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "queries": self.queries,
            "candidates_before_truncation": self.candidates_before_truncation,
            "pool_size": len(self.pool),
            "returned": len(self.evidence),
            "per_query_hit_counts": self.per_query_counts,
            "channel_hit_counts": self.channel_counts,
            # Which document each query actually ranked, which is what makes a
            # missing passage traceable to the query that should have found it.
            # Top five per query; the full pool would bloat the artifact.
            "query_rankings": {
                query: [key for key, _ in sorted(hits.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]
                for query, hits in self.query_hits.items()
            },
            "evidence": [item.provenance() for item in self.evidence],
        }


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())



# The floor below which two scores are the same number measured twice.
SCORE_EPSILON = 1e-6

# How far past `top_k` a dense channel looks before truncating. Large enough that
# a tie straddling the cut is resolved inside the sorted pool rather than by
# whichever backend happened to hand a document over; small enough to be free.
OVERFETCH = 10


def order_hits(hits):
    """Order a channel's hits by score, breaking ties on ``doc_id``.

    RRF weights by rank -- ``weight / (fusion_k + rank + 1)`` -- so two documents
    with an identical score contribute *different* fused scores according to
    which one the underlying scan returned first. Nothing specified that order,
    which made it an accident rather than a decision.

    And a tie did not stay contained. Measured across three compounds by
    swapping one backend for another that resolved ties differently: the fused
    score of **3.9% of documents present in both windows moved**, and membership
    changed in 6 of 48 retrieval windows -- in one case dropping a document
    scoring 0.567 in favour of one scoring 0.152. Both orderings were "correct";
    the documents were tied. Only the consequences differed.

    Sorting here makes the choice specified and identical for every backend, so
    the same corpus and the same queries produce the same windows twice. That is
    a property the pipeline did not previously have. ``rank`` is renumbered
    because fusion reads it and re-sorting without renumbering would change
    nothing.
    """
    # Quantised, not compared exactly. Two backends computing the same cosine
    # by different summation orders disagree by about 2e-7 -- roughly two
    # float32 ulp -- and on exact comparison that is enough to let a pair swap,
    # which then moves fused scores by rank exactly as a true tie does.
    # Measured: pinning exact ties alone took the share of documents whose fused
    # score moved between backends from 3.90% to 1.45%; the remainder was this.
    #
    # `SCORE_EPSILON` sits an order of magnitude above float32 epsilon (1.19e-7)
    # and far below any difference that means anything in a cosine over embedded
    # text, so it flattens noise without flattening signal.
    ordered = sorted(hits, key=lambda hit: (-round(hit.score / SCORE_EPSILON), hit.doc_id))
    # Assigned rather than reconstructed: a channel may return any object with
    # `doc_id`, `score` and `rank`, and requiring a dataclass here would couple
    # fusion to one hit type. The objects are freshly built per search, so
    # renumbering them in place has no reach beyond this call.
    for rank, hit in enumerate(ordered):
        hit.rank = rank
    return ordered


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
        hype_store: VectorStore | None = None,
        graph: Any = None,
    ) -> None:
        self.embedder = embedder
        self.chunk_store = chunk_store
        self.fact_store = fact_store
        self.chunk_index = chunk_index
        self.fact_index = fact_index
        # Both optional, both absent by default, and both additive: with neither
        # supplied this class behaves exactly as it did before they existed.
        # `hype_store` holds hypothetical questions written about facts, and a
        # hit on one resolves to its parent fact before it is evidence. `graph`
        # is anything with a `candidates(terms, domain, limit)` method -- kept
        # duck-typed rather than imported, because the graph module reads the
        # grounding vocabulary and importing it here would close a cycle.
        self.hype_store = hype_store
        self.graph = graph
        self.config = config
        # Read the collections into one array each when asked for. Costs one
        # scroll per collection at construction -- about 51s for the 168,069
        # facts -- and repays it after roughly a hundred queries, against the
        # 1,335 a single report issues. Off by default, so a run that does not
        # ask for it pays nothing and behaves exactly as before.
        backend = str(config.get("storage.dense_backend", "qdrant")).lower()
        self.chunk_matrix = (
            index_from_store(chunk_store)
            if backend == "matrix" and chunk_store is not None
            else None
        )
        self.fact_matrix = (
            index_from_store(fact_store)
            if backend == "matrix" and fact_store is not None
            else None
        )
        self.weights = {
            **DEFAULT_CHANNEL_WEIGHTS,
            **(config.get("retrieval.channel_weights") or {}),
        }
        self.fusion_k = int(config.get("retrieval.fusion_k", 60))
        self.entity_boost = float(config.get("retrieval.entity_boost", 0.35))
        self.reused_penalty = float(config.get("retrieval.reused_evidence_penalty", 0.5))
        self.fusion_mode = str(config.get("retrieval.fusion_mode", "span")).lower()
        self.span_reserve = float(config.get("retrieval.span_reserve", 0.6))
        self.max_per_source = int(config.get("retrieval.max_items_per_source", 8))
        self.pool_multiplier = int(config.get("retrieval.candidate_pool_multiplier", 4))
        # Where retrieval time actually goes, accumulated across every call.
        #
        # This exists because the only timer in the pipeline measures model time
        # (`LocalLLM._record`), so "retrieval and embedding" has only ever been
        # known by subtraction: a trenbolone report is 2159.7s wall against
        # 1335.9s of model time, leaving 823.8s that nothing attributes. That
        # figure has been read as the embedded Qdrant collection, and it may not
        # be -- `bm25.py` is a pure-Python posting-list loop over 168,069
        # documents run twice per query, and a store migration would not move it
        # by a millisecond. Guessing which half to optimise is what this
        # replaces.
        #
        # Never reset automatically: a caller that wants per-stage figures calls
        # `reset_channel_timing()` itself.
        self.channel_seconds: dict[str, float] = defaultdict(float)
        self.channel_calls: dict[str, int] = defaultdict(int)

    # -- channels ---------------------------------------------------------
    def reset_channel_timing(self) -> None:
        self.channel_seconds = defaultdict(float)
        self.channel_calls = defaultdict(int)

    def channel_timing(self) -> dict[str, dict[str, float]]:
        """What each channel cost, in seconds and in calls."""
        return {
            name: {
                "seconds": round(self.channel_seconds[name], 4),
                "calls": self.channel_calls[name],
            }
            for name in sorted(self.channel_seconds)
        }

    @contextmanager
    def _timed(self, name: str):
        started = perf_counter()
        try:
            yield
        finally:
            self.channel_seconds[name] += perf_counter() - started
            self.channel_calls[name] += 1

    @staticmethod
    def _dense_hits(store, index, vector: Sequence[float], top_k: int):
        """One query's dense hits, from the matrix index when there is one.

        The single place that decides which backend answers, so the choice
        cannot drift between the chunk and fact channels. When ``index`` is
        ``None`` this is exactly the call the retriever has always made.
        """
        if top_k <= 0:
            return []
        # Fetch past the cut, order deterministically, then truncate.
        #
        # Truncation otherwise happens inside the backend: ask for `top_k` and
        # the store returns its own `top_k`, so documents tied *at the k-th
        # position* come back as different SETS rather than a different order,
        # and no amount of sorting afterwards can recover a document that was
        # never handed over. Measured on the live corpus at top_k=10, 2 of 60
        # queries returned a different set between backends; fetching
        # `OVERFETCH` past the cut and truncating after the sort took that to 0.
        #
        # Nearly free: an exhaustive scan costs the same whatever k is, so the
        # extra work is a slightly larger partition, not a second pass.
        wanted = top_k + OVERFETCH
        if index is not None:
            hits = index.search(vector, wanted)
        elif store is not None:
            hits = store.search(vector, wanted)
        else:
            return []
        return order_hits(hits)[:top_k]

    def _dense(self, store: VectorStore | None, vector: Sequence[float], top_k: int, name: str = "dense", index=None):
        if (store is None and index is None) or top_k <= 0:
            return []
        with self._timed(name):
            return self._dense_hits(store, index, vector, top_k)

    def _lexical(self, index: BM25Index | None, query: str, top_k: int, name: str = "lexical"):
        if index is None or top_k <= 0:
            return []
        with self._timed(name):
            # Same reasoning as the dense channels: BM25 scores tie too, and a
            # tied pair ordered by posting-list position feeds fusion an
            # unspecified rank.
            return order_hits(index.search(query, top_k))

    # -- main -------------------------------------------------------------
    def retrieve(
        self,
        queries: Sequence[str],
        *,
        aliases: Sequence[str] = (),
        limit: int | None = None,
        demote: Collection[str] = (),
        graph_domain: str = "",
    ) -> RetrievalRun:
        """Run every query across every channel and fuse the union.

        ``demote`` holds document IDs an earlier section already used. A corpus
        usually contains a few passages that outrank everything for any query
        about the compound — one long, thorough video — and without this they
        fill every section, producing nine variations on the same material.
        Demoted items are down-weighted rather than excluded, so a passage that
        genuinely belongs in two sections can still appear in both.

        ``graph_domain`` turns on the graph channel for one risk domain. It adds
        candidates and changes no tuning: they are scored by rank through the
        same fusion constant and then allocated by the same ``select_evidence``
        as everything else, so a graph candidate nothing agrees with can still
        lose its slot.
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
        hype_k = int(config.get("retrieval.hype_top_k", 10))
        final_k = limit if limit is not None else int(config.get("retrieval.final_rerank_k", 45))

        # One batched embedding call for every query in the section.
        with self._timed("embedding"):
            vectors = self.embedder.embed_queries(clean_queries)

        scores: dict[tuple[str, str], float] = defaultdict(float)
        # query -> "kind:doc_id" -> score contributed by that query alone. RRF
        # across the channels of one query, which is the case RRF is built for.
        query_hits: dict[str, dict[str, float]] = defaultdict(dict)
        matched: dict[tuple[str, str], list[str]] = defaultdict(list)
        channels: dict[tuple[str, str], set[str]] = defaultdict(set)
        payloads: dict[tuple[str, str], dict[str, Any]] = {}
        texts: dict[tuple[str, str], str] = {}
        per_query: dict[str, int] = {}
        channel_counts: dict[str, int] = defaultdict(int)

        def record(
            kind: str,
            doc_id: str,
            rank: int,
            channel: str,
            query: str,
            payload=None,
            text=None,
            *,
            is_real_query: bool = True,
        ):
            key = (kind, doc_id)
            contribution = self.weights.get(channel, 1.0) / (self.fusion_k + rank + 1)
            scores[key] += contribution
            bucket = query_hits[query]
            bucket[f"{kind}:{doc_id}"] = bucket.get(f"{kind}:{doc_id}", 0.0) + contribution
            if is_real_query and query not in matched[key]:
                matched[key].append(query)
            channels[key].add(channel)
            channel_counts[channel] += 1
            if payload is not None and key not in payloads:
                payloads[key] = payload
            if text is not None and key not in texts:
                texts[key] = text

        for query, vector in zip(clean_queries, vectors):
            before = len(scores)
            for hit in self._dense(self.chunk_store, vector, dense_k, "chunk_dense", self.chunk_matrix):
                # `or None`, because an empty payload is *absent*, not known. The
                # matrix backend carries no payloads -- it holds vectors -- and
                # recording `{}` marked the document as hydrated, so `_hydrate`
                # skipped it, the text never arrived and the evidence was
                # dropped. Every dense hit vanished from the run while the
                # channel counts still looked healthy.
                record("chunk", hit.doc_id, hit.rank, "chunk_dense", query,
                       hit.payload or None, (hit.payload or {}).get("text") or None)
            for hit in self._dense(self.fact_store, vector, fact_dense_k, "fact_dense", self.fact_matrix):
                record("fact", hit.doc_id, hit.rank, "fact_dense", query,
                       hit.payload or None, (hit.payload or {}).get("text") or None)
            for hit in self._lexical(self.chunk_index, query, lexical_k, "chunk_lexical"):
                record("chunk", hit.doc_id, hit.rank, "chunk_lexical", query)
            for hit in self._lexical(self.fact_index, query, fact_lexical_k, "fact_lexical"):
                record("fact", hit.doc_id, hit.rank, "fact_lexical", query)
            # HyPE: the query is compared against questions written *about* a
            # fact rather than against the fact's own wording, which is what
            # reaches a fact whose phrasing and the query's never meet. The hit
            # is recorded against the parent fact with no payload and no text,
            # so `_hydrate` fetches the real fact from the fact store below and
            # the question itself can never become evidence.
            for hit in self._dense(self.hype_store, vector, hype_k, "hype"):
                parent = str(hit.payload.get("parent_fact_id") or "")
                if parent:
                    record("fact", parent, hit.rank, "hype", query)
            per_query[query] = len(scores) - before

        # Entity channel: passages that name the compound, independent of how
        # any individual query happened to be phrased.
        alias_terms = [alias for alias in aliases if alias and alias.strip()]
        if alias_terms and entity_k > 0:
            if self.chunk_index is not None:
                with self._timed("entity_chunk"):
                    found = self.chunk_index.documents_containing(alias_terms, entity_k)
                for rank, doc_id in enumerate(found):
                    record("chunk", doc_id, rank, "entity", ENTITY_QUERY, is_real_query=False)
            if self.fact_index is not None:
                with self._timed("entity_fact"):
                    found = self.fact_index.documents_containing(alias_terms, entity_k)
                for rank, doc_id in enumerate(found):
                    record("fact", doc_id, rank, "entity", ENTITY_QUERY, is_real_query=False)

        # Graph channel: facts already linked to this compound and to the risk
        # domain being explored. Offered as candidates, ranked by how many of
        # the domain's concerns they touch, and then judged by the same
        # allocation as everything else.
        if graph_domain and self.graph is not None and alias_terms:
            graph_k = int(self.config.get("retrieval.graph_top_k", 40))
            if graph_k > 0:
                with self._timed("graph"):
                    found = self.graph.candidates(alias_terms, graph_domain, graph_k)
                for rank, doc_id in enumerate(found):
                    record("fact", doc_id, rank, "graph", GRAPH_QUERY, is_real_query=False)

        with self._timed("hydration"):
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
            multiplier = 1.0
            if alias_pattern is not None and alias_pattern.search(text.lower()):
                multiplier *= 1.0 + self.entity_boost
            if doc_id in demoted:
                multiplier *= 1.0 - self.reused_penalty
            if multiplier != 1.0:
                # Applied to each query's contribution as well as to the total,
                # so the two orderings stay consistent: the summed score remains
                # the sum of the per-query scores that span allocation reads.
                score *= multiplier
                for bucket in query_hits.values():
                    if f"{kind}:{doc_id}" in bucket:
                        bucket[f"{kind}:{doc_id}"] *= multiplier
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
        pool = self._deduplicate(items)[: max(final_k, final_k * self.pool_multiplier)]
        selected = select_evidence(
            pool,
            query_hits,
            final_k=final_k,
            mode=self.fusion_mode,
            span_reserve=self.span_reserve,
            max_items_per_source=self.max_per_source,
            query_order=[*clean_queries, ENTITY_QUERY, GRAPH_QUERY],
        )
        return RetrievalRun(
            queries=clean_queries,
            evidence=selected,
            pool=pool,
            query_hits={query: dict(hits) for query, hits in query_hits.items()},
            per_query_counts=per_query,
            channel_counts=dict(channel_counts),
            candidates_before_truncation=len(items),
        )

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


def select_evidence(
    pool: Sequence[Evidence],
    query_hits: dict[str, dict[str, float]],
    *,
    final_k: int,
    mode: str = "span",
    span_reserve: float = 0.6,
    max_items_per_source: int = 0,
    query_order: Sequence[str] = (),
) -> list[Evidence]:
    """Choose the section's evidence set from a ranked pool.

    ``span`` mode fills most of the budget by round-robin over the queries: each
    one offers its best document that nobody has taken yet, so every question the
    planner or the coverage loop asked gets an answer even when that answer is
    obscure. The remainder fills by summed score, which is what keeps the
    passages several queries agree on. ``sum`` mode is the previous behaviour,
    kept so an older report can be reproduced.

    ``max_items_per_source`` is a soft cap. One long, thorough source otherwise
    takes half a section; but a compound with little coverage must not lose
    evidence to a diversity rule, so the cap relaxes rather than under-fill.
    """
    if final_k <= 0 or not pool:
        return []
    if mode not in {"span", "sum"}:
        raise ValueError(f"unsupported retrieval.fusion_mode {mode!r}; use span or sum")

    by_key = {item.key: item for item in pool}
    ordered = sorted(pool, key=lambda item: (-item.score, item.doc_id))

    chosen: dict[str, Evidence] = {}
    per_source: dict[str, int] = defaultdict(int)

    def take(item: Evidence, *, respect_cap: bool = True) -> bool:
        if item.key in chosen:
            return False
        if (
            respect_cap
            and max_items_per_source > 0
            and per_source[item.source_id] >= max_items_per_source
        ):
            return False
        chosen[item.key] = item
        per_source[item.source_id] += 1
        return True

    if mode == "span" and query_hits:
        reserve = min(final_k, max(0, round(final_k * span_reserve)))
        ranked = {
            query: [
                key
                for key, _ in sorted(hits.items(), key=lambda kv: (-kv[1], kv[0]))
                if key in by_key
            ]
            for query, hits in query_hits.items()
        }
        # A section asks more questions than the reserve has slots, so the order
        # queries are served in decides which ones get an answer. Serve the
        # queries the score-ordered tier will NOT serve: ascending by the summed
        # score of the query's own best candidate. A question whose best answer
        # already outranks everything is covered by tier 2 anyway; a question
        # whose best answer scores near the bottom is the one that vanishes --
        # which is every query the coverage loop adds, since its finds have no
        # accumulated score. Position in `query_order` breaks ties so the result
        # stays deterministic.
        position_of = {query: index for index, query in enumerate(query_order)}
        queries = sorted(
            (query for query in ranked if ranked[query]),
            key=lambda query: (
                by_key[ranked[query][0]].score,
                position_of.get(query, len(position_of)),
                query,
            ),
        )
        cursor: dict[str, int] = {query: 0 for query in queries}

        progressed = True
        while progressed and len(chosen) < reserve:
            progressed = False
            for query in queries:
                if len(chosen) >= reserve:
                    break
                keys = ranked[query]
                position = cursor[query]
                while position < len(keys):
                    candidate = by_key[keys[position]]
                    position += 1
                    # A key blocked by the cap is stepped over, not waited on:
                    # this query moves on to its next-best answer elsewhere.
                    if take(candidate):
                        progressed = True
                        break
                cursor[query] = position

    for item in ordered:
        if len(chosen) >= final_k:
            break
        take(item)

    if len(chosen) < final_k:
        # Nothing left that the cap allows. Filling matters more than balance.
        for item in ordered:
            if len(chosen) >= final_k:
                break
            take(item, respect_cap=False)

    selected = sorted(chosen.values(), key=lambda item: (-item.score, item.doc_id))[:final_k]
    for position, item in enumerate(selected, start=1):
        item.label = f"E{position}"
    return selected


def merge_runs(
    runs: Sequence[RetrievalRun],
    limit: int,
    *,
    mode: str = "span",
    span_reserve: float = 0.6,
    max_items_per_source: int = 0,
) -> RetrievalRun:
    """Union several retrieval passes (initial plus coverage rounds).

    The union is over each pass full candidate pool, not its selected set, and
    the selection is then made once over everything. Merging only the selected
    sets meant a coverage pass could contribute nothing: its finds were scored
    against an initial pass that had already accumulated fifty queries worth of
    fusion score, and lost every time.

    Scores add across passes so a passage confirmed by a follow-up query rises,
    and query attribution is preserved for debugging.
    """
    merged: dict[str, Evidence] = {}
    query_hits: dict[str, dict[str, float]] = defaultdict(dict)
    queries: list[str] = []
    order: list[str] = []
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
        for query, hits in run.query_hits.items():
            if query not in order:
                order.append(query)
            bucket = query_hits[query]
            for key, value in hits.items():
                bucket[key] = bucket.get(key, 0.0) + value
        # A pass carrying no pool (a hand-built run in a test) still merges on
        # the strength of what it selected.
        for item in run.pool or run.evidence:
            existing = merged.get(item.key)
            if existing is None:
                merged[item.key] = Evidence(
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

    pool = sorted(merged.values(), key=lambda item: (-item.score, item.doc_id))
    selected = select_evidence(
        pool,
        query_hits,
        final_k=limit,
        mode=mode,
        span_reserve=span_reserve,
        max_items_per_source=max_items_per_source,
        query_order=order,
    )
    return RetrievalRun(
        queries=queries,
        evidence=selected,
        pool=pool,
        query_hits={query: dict(hits) for query, hits in query_hits.items()},
        per_query_counts=per_query,
        channel_counts=dict(channel_counts),
        candidates_before_truncation=candidates,
    )

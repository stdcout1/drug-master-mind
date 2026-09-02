"""Idempotent corpus indexing.

Re-running ingestion must be free for unchanged transcripts and must not create
duplicate records. Three things make that true:

* chunk and fact IDs are content hashes, so identical input yields identical IDs;
* Qdrant point IDs are derived from those IDs, so a re-write is an upsert;
* a manifest records the SHA-256 of every transcript already indexed together
  with the chunking and embedding settings used, so a run can tell the
  difference between "unchanged", "edited", "new", and "settings changed".

Lexical indexes are rebuilt from the corpus on every run because re-chunking is
cheap and involves no model calls; only embedding and fact extraction are
skipped for unchanged material.

The manifest is a report, not the record. What has actually been extracted is
held by the content-addressed fact cache under `storage/facts/`, and what has
actually been indexed is held by Qdrant; the manifest only describes them. The
distinction is not academic. Bumping `MANIFEST_VERSION` makes `load_manifest`
discard the file, and that once erased `facts_indexed` for all 854 sources while
53,968 extracted facts sat untouched on disk. Every later run read the manifest,
concluded the corpus had no facts, and left the lexical fact index at the 1,502
entries a much earlier run had written -- so the term-matching half of hybrid
retrieval was searching 3% of the facts while the vector half searched all of
them, and nothing reported a problem.

So absence of bookkeeping is not absence of data. A source counts as extracted
when the cache holds an entry for every one of its chunks, the manifest is
rewritten from that, and both derived indexes are repaired from it for no model
calls.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

from dmm.ingestion.asr_corrections import correct_document
from dmm.ingestion.chunker import Chunk, chunk_document, embedding_text
from dmm.ingestion.fact_extractor import Fact, FactCache, FactExtractor, facts_from_cached
from dmm.ingestion.source import SourceDocument, SourceLoader
from dmm.ingestion.catalog_loader import CatalogLoader
from dmm.ingestion.transcript_loader import TranscriptLoader
from dmm.ingestion.wiki_loader import WikiLoader, WikiPolicy
from dmm.models.embeddings import Embedder
from dmm.models.ollama_client import LocalLLM
from dmm.retrieval.bm25 import BM25Index
from dmm.retrieval.store import VectorStore, chunk_store, fact_store, open_client

MANIFEST_VERSION = 4

# A fact stores a snapshot of its chunk's provenance, so a change to the chunk
# payload leaves already-indexed facts describing the old shape. This version is
# deliberately separate from the extraction fingerprint: bumping the fingerprint
# re-runs the model over every chunk (a day of GPU), while bumping this one only
# rebuilds the fact records from cache. Bump it whenever `Fact.payload()` or
# `_provenance()` changes what a fact carries.
#
# 2: source_type and locator, added when ingestion became multi-source. Facts
#    extracted before that carried both as empty strings.
FACT_PAYLOAD_VERSION = 2

# Measured on an RTX 4070 with qwen3.5:4b. Only used to warn about the size of a
# run before it starts, so being off by a factor is harmless.
SECONDS_PER_CHUNK_ESTIMATE = 6.0
CHUNK_BM25_FILE = "chunks.bm25"
FACT_BM25_FILE = "facts.bm25"

# Extraction runs for hours, and the manifest used to be written only after the
# last source. Killing a twelve-hour run therefore threw away the record of all
# of it. The cache made that recoverable rather than fatal, but a run should not
# depend on being allowed to finish, so progress is written down as it is made.
CHECKPOINT_EVERY_SOURCES = 10


@dataclass
class IngestStats:
    sources_seen: int = 0
    sources_indexed: int = 0
    sources_unchanged: int = 0
    sources_removed: int = 0
    by_type: dict[str, int] = field(default_factory=dict)
    chunks_total: int = 0
    chunks_embedded: int = 0
    facts_total: int = 0
    facts_embedded: int = 0
    facts_refreshed: int = 0
    facts_recovered: int = 0
    embedding_cache_hits: int = 0
    errors: list[dict[str, str]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "sources_seen": self.sources_seen,
            "sources_indexed": self.sources_indexed,
            "sources_unchanged": self.sources_unchanged,
            "sources_removed": self.sources_removed,
            "chunks_by_source_type": self.by_type,
            "chunks_total": self.chunks_total,
            "chunks_embedded": self.chunks_embedded,
            "facts_total": self.facts_total,
            "facts_embedded": self.facts_embedded,
            "facts_refreshed": self.facts_refreshed,
            "facts_recovered": self.facts_recovered,
            "embedding_cache_hits": self.embedding_cache_hits,
            "errors": self.errors,
        }


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": MANIFEST_VERSION, "sources": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"schema_version": MANIFEST_VERSION, "sources": {}}
    if data.get("schema_version") != MANIFEST_VERSION or not isinstance(data.get("sources"), dict):
        return {"schema_version": MANIFEST_VERSION, "sources": {}}
    return data


def save_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    temp.replace(path)


def _settings_fingerprint(config, embedder_model: str) -> dict[str, Any]:
    return {
        "chunk_size": int(config.get("chunking.chunk_size")),
        "chunk_overlap": int(config.get("chunking.chunk_overlap")),
        "min_chunk_chars": int(config.get("chunking.min_chunk_chars")),
        "context_chars": int(config.get("chunking.context_chars")),
        "embedding_model": embedder_model,
    }


def _fact_fingerprint(config) -> dict[str, Any]:
    return {
        "model": str(config.get("facts.model")),
        "prompt_version": int(config.get("facts.prompt_version", 1)),
        "max_facts_per_chunk": int(config.get("facts.max_facts_per_chunk", 16)),
    }


class Indexer:
    def __init__(
        self,
        config,
        *,
        embedder: Embedder | None = None,
        llm: LocalLLM | None = None,
        client=None,
        log: Callable[[str], None] = print,
    ) -> None:
        self.config = config
        self.log = log
        self.embedder = embedder or Embedder.from_config(config)
        self.client = client or open_client(config)
        self.chunks = chunk_store(self.client, config)
        self.facts = fact_store(self.client, config)
        self._llm = llm
        self.stats = IngestStats()
        self._stored_facts: set[str] | None = None

    @property
    def llm(self) -> LocalLLM:
        if self._llm is None:
            self._llm = LocalLLM.from_config(self.config)
        return self._llm

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:  # noqa: BLE001 - closing an embedded store is best effort
            pass

    def loaders(self, transcripts_dir: Path) -> list[SourceLoader]:
        """Every enabled corpus input, in a fixed order so runs are reproducible."""
        config = self.config
        active: list[SourceLoader] = []
        if config.get("corpus.index_transcripts", True):
            active.append(TranscriptLoader(transcripts_dir))
        if config.get("corpus.index_catalog", True):
            active.append(CatalogLoader(config.resolve("corpus.catalog_dir", "catalog")))
        if config.get("corpus.index_wiki", True):
            policy_path = config.resolve("corpus.wiki_policy", "config/wiki_sources.yaml")
            if policy_path.is_file():
                active.append(
                    WikiLoader(
                        WikiPolicy.load(
                            policy_path,
                            root_override=config.resolve("corpus.wiki_dir"),
                        ),
                        report_path=self.config.storage_root / "wiki-policy-report.json",
                    )
                )
        return active

    # -- main entry point -------------------------------------------------
    def ingest(
        self,
        transcripts_dir: Path | None = None,
        *,
        extract_facts: bool | None = None,
        force: bool = False,
        limit: int | None = None,
    ) -> IngestStats:
        config = self.config
        directory = transcripts_dir or config.resolve("corpus.transcripts_dir", "transcripts")
        if config.get("corpus.index_transcripts", True) and not directory.is_dir():
            raise FileNotFoundError(f"transcript directory not found: {directory}")

        want_facts = config.get("facts.enabled", True) if extract_facts is None else extract_facts
        manifest = load_manifest(config.manifest_path)
        settings = _settings_fingerprint(config, self.embedder.model)
        fact_settings = _fact_fingerprint(config)
        # Facts whose payload predates the current shape are rebuilt from cache
        # rather than re-extracted, which costs no model calls.
        fact_payload_stale = manifest.get("fact_payload_version") != FACT_PAYLOAD_VERSION
        settings_changed = manifest.get("settings") != settings
        # A manifest that never recorded the fact settings has not disagreed with
        # them. Reading `None` as "changed" is what turned a lost manifest into a
        # corpus-wide re-extraction that no run ever survived long enough to do.
        recorded_fact_settings = manifest.get("fact_settings")
        fact_settings_changed = (
            recorded_fact_settings is not None and recorded_fact_settings != fact_settings
        )
        if settings_changed and manifest.get("sources"):
            self.log("[ingest] chunking or embedding settings changed; reindexing every source")

        fact_cache = FactCache(
            config.facts_dir,
            model=str(fact_settings["model"]),
            prompt_version=int(fact_settings["prompt_version"]),
        )
        extractor = (
            FactExtractor(
                self.llm,
                model=str(fact_settings["model"]),
                cache=fact_cache,
                max_facts_per_chunk=int(fact_settings["max_facts_per_chunk"]),
                num_predict=int(config.get("facts.num_predict", 2048)),
            )
            if want_facts
            else None
        )

        if extractor is not None:
            self._announce_extraction(manifest, limit)

        sources: dict[str, dict[str, Any]] = {}
        all_chunks: list[Chunk] = []
        all_facts: list[Fact] = []
        # --limit caps the sources this run does *work* on, not the ones it walks
        # past. Counting files walked made the limit stop at the same first N
        # every time, so `--facts --limit 25` could never advance beyond the
        # first 25 transcripts however often it was run.
        worked = 0
        budget_spent = False

        for loader in self.loaders(directory):
            if budget_spent:
                break
            for path, document, error in loader.iter_documents():
                if limit is not None and worked >= limit:
                    budget_spent = True
                    break
                self.stats.sources_seen += 1
                if document is None:
                    self.stats.errors.append({"path": str(path), "error": error or "unknown"})
                    self.log(f"[skip] {path.name}: {error}")
                    continue
                document = correct_document(document)

                chunks = chunk_document(
                    document,
                    chunk_size=settings["chunk_size"],
                    chunk_overlap=settings["chunk_overlap"],
                    min_chunk_chars=settings["min_chunk_chars"],
                    context_chars=settings["context_chars"],
                )
                all_chunks.extend(chunks)
                self.stats.chunks_total += len(chunks)
                self.stats.by_type[document.source_type] = (
                    self.stats.by_type.get(document.source_type, 0) + len(chunks)
                )

                previous = manifest["sources"].get(document.source_id)
                chunks_current = (
                    previous is not None
                    and not force
                    and not settings_changed
                    and previous.get("sha256") == document.sha256
                    and previous.get("chunks_indexed")
                )
                # The cache is keyed by chunk content hash, model, and prompt
                # version, so an entry for every chunk is itself the record that
                # the work was done. Asking it costs a JSON read and cannot be
                # invalidated by a manifest that was thrown away. Deliberately
                # not gated on `chunks_current`: edited text yields new chunk IDs
                # and misses the cache on its own, so making a re-index of the
                # chunks imply a re-extraction of the facts only means `--force`
                # and a lost manifest each cost a day of GPU for nothing.
                facts_current = not fact_settings_changed and self._facts_cached(fact_cache, chunks)

                record: dict[str, Any] = {
                    "path": str(path).replace(chr(92), "/"),
                    "source_type": document.source_type,
                    "sha256": document.sha256,
                    "title": document.title,
                    "chunk_count": len(chunks),
                    "chunk_ids": [chunk.chunk_id for chunk in chunks],
                    "chunks_indexed": True,
                    "facts_indexed": bool(previous.get("facts_indexed")) if previous else False,
                    "fact_count": int(previous.get("fact_count", 0)) if previous else 0,
                    "indexed_at": previous.get("indexed_at") if previous else None,
                }

                did_work = False
                if chunks_current:
                    self.stats.sources_unchanged += 1
                else:
                    self._index_chunks(document.source_id, chunks, replace=previous is not None)
                    record["indexed_at"] = datetime.now(UTC).isoformat()
                    self.stats.sources_indexed += 1
                    did_work = True

                if facts_current:
                    # Rebuilding a payload is bookkeeping, not extraction, so it
                    # runs whether or not this invocation asked for facts. It
                    # costs no model calls and heals provenance in place.
                    cached_facts = self._cached_facts(fact_cache, chunks)
                    all_facts.extend(cached_facts)
                    self.stats.facts_total += len(cached_facts)
                    # Extraction writes the cache before it embeds, so that being
                    # killed during the expensive half does not discard the model
                    # calls that were already paid for. The price is that the
                    # store can hold fewer facts than the cache does -- one source
                    # was left 402 of its 475 facts short that way. The cache has
                    # the text, so the gap is closed here for no model calls.
                    stored = self._stored_fact_ids()
                    lost = [fact for fact in cached_facts if fact.fact_id not in stored]
                    if cached_facts and (force or fact_payload_stale or lost):
                        self._index_facts(document.source_id, cached_facts, replace=True)
                        self.stats.facts_refreshed += len(cached_facts)
                        self.stats.facts_recovered += len(lost)
                    # Written down again even when nothing needed repair: this is
                    # the manifest catching up with what the cache already knew.
                    record["facts_indexed"] = True
                    record["fact_count"] = len(cached_facts)
                elif extractor is not None:
                    did_work = True
                    facts = extractor.extract_many(chunks)
                    fact_cache.flush()
                    all_facts.extend(facts)
                    self.stats.facts_total += len(facts)
                    self._index_facts(document.source_id, facts, replace=previous is not None)
                    record["facts_indexed"] = True
                    record["fact_count"] = len(facts)
                    self.log(
                        f"[facts] {document.source_id}: {len(facts)} facts from {len(chunks)} chunks"
                    )

                sources[document.source_id] = record
                worked += int(did_work)
                if extractor is not None and did_work and worked % CHECKPOINT_EVERY_SOURCES == 0:
                    self._checkpoint(manifest, sources, settings, fact_settings)
                if self.stats.sources_seen % 25 == 0:
                    self.log(
                        f"[ingest] {self.stats.sources_seen} sources, "
                        f"{self.stats.chunks_total} chunks, {self.stats.facts_total} facts"
                    )

        removed = set(manifest["sources"]) - set(sources)
        if limit is None:
            for source_id in sorted(removed):
                self.chunks.delete_by_source(source_id)
                self.facts.delete_by_source(source_id)
                self.stats.sources_removed += 1
                self.log(f"[remove] source no longer present: {source_id}")
        else:
            # A partial run must not treat unvisited sources as deleted.
            for source_id in removed:
                sources[source_id] = manifest["sources"][source_id]

        self._build_lexical_indexes(
            all_chunks,
            all_facts,
            partial=limit is not None,
            rebuild_facts=extractor is not None or bool(all_facts),
        )
        self._build_evidence_graph(all_facts, partial=limit is not None)

        self.stats.embedding_cache_hits = self.embedder.cache_hit_count
        manifest.update(
            {
                "schema_version": MANIFEST_VERSION,
                "generated_at": datetime.now(UTC).isoformat(),
                "settings": settings,
                "fact_settings": (
                    fact_settings
                    if extractor is not None or all_facts
                    else manifest.get("fact_settings")
                ),
                "fact_payload_version": (
                    FACT_PAYLOAD_VERSION if limit is None else manifest.get("fact_payload_version")
                ),
                "embedding_dimensions": self.embedder.dimensions,
                "sources": sources,
                "stats": self.stats.as_dict(),
            }
        )
        save_manifest(self.config.manifest_path, manifest)
        return self.stats

    # -- helpers ----------------------------------------------------------
    def _announce_extraction(self, manifest: dict[str, Any], limit: int | None) -> None:
        """Say what extraction is about to cost, before it starts costing it.

        Extraction is one model call per chunk and runs into hours. A run that
        long should not begin with a silent prompt and no output until the first
        source finishes.
        """
        pending = [
            record
            for record in (manifest.get("sources") or {}).values()
            if not record.get("facts_indexed")
        ]
        if limit is not None:
            pending = pending[:limit]
        chunks = sum(int(record.get("chunk_count", 0)) for record in pending)
        if not chunks:
            return
        hours = chunks * SECONDS_PER_CHUNK_ESTIMATE / 3600
        self.log(
            f"[facts] extraction on: {len(pending)} sources, about {chunks} chunks, "
            f"roughly {hours:.1f}h at one model call each. Cached chunks are skipped "
            "and interrupting is safe -- a rerun resumes."
        )

    def _checkpoint(
        self,
        manifest: dict[str, Any],
        sources: dict[str, dict[str, Any]],
        settings: dict[str, Any],
        fact_settings: dict[str, Any],
    ) -> None:
        """Write down the sources finished so far, mid-run.

        Merged over the previous manifest rather than replacing it, because the
        sources this run has not reached yet are not deleted -- they are simply
        not done. `fact_payload_version` is deliberately not written here: that
        claim is only true once every source has been visited.
        """
        save_manifest(
            self.config.manifest_path,
            {
                **manifest,
                "schema_version": MANIFEST_VERSION,
                "generated_at": datetime.now(UTC).isoformat(),
                "settings": settings,
                "fact_settings": fact_settings,
                "sources": {**manifest.get("sources", {}), **sources},
                "stats": self.stats.as_dict(),
            },
        )
        self.log(f"[ingest] checkpoint: {len(sources)} sources recorded, {self.stats.facts_total} facts")

    def _stored_fact_ids(self) -> set[str]:
        """Every fact ID the vector store actually holds.

        One scroll over the collection, taken lazily and kept, because it is the
        only way to tell a fact that was extracted from a fact that was extracted
        *and* indexed. Measured at 3.6s for 53,566 points, paid once per run and
        only by a run that found cached facts to check.
        """
        if self._stored_facts is None:
            self._stored_facts = self.facts.known_ids()
        return self._stored_facts

    def _facts_cached(self, cache: FactCache, chunks: list[Chunk]) -> bool:
        """True when the cache holds an entry for every chunk of a source.

        Whole sources only. Extraction flushes once per source, so a source is
        cached completely or not at all, and accepting a partial one would write
        off the chunks a killed run never reached.
        """
        return bool(chunks) and all(
            cache.get(chunk.source_id, chunk.chunk_id) is not None for chunk in chunks
        )

    def _cached_facts(self, cache: FactCache, chunks: list[Chunk]) -> list[Fact]:
        """Rebuild facts from the cache alone. Never calls a model."""
        facts: list[Fact] = []
        for chunk in chunks:
            cached = cache.get(chunk.source_id, chunk.chunk_id)
            if cached is not None:
                facts.extend(facts_from_cached(chunk, cached))
        return facts

    def _index_chunks(self, source_id: str, chunks: list[Chunk], *, replace: bool) -> None:
        if replace:
            # Content-addressed IDs change when text changes, so stale points
            # from a previous version of this source must go explicitly.
            self.chunks.delete_by_source(source_id)
        if not chunks:
            return
        vectors = self.embedder.embed_documents([embedding_text(chunk) for chunk in chunks])
        records = [
            (chunk.chunk_id, chunk.text, chunk.payload(), vector)
            for chunk, vector in zip(chunks, vectors)
        ]
        self.chunks.upsert(records)
        self.stats.chunks_embedded += len(records)

    def _index_facts(self, source_id: str, facts: list[Fact], *, replace: bool) -> None:
        if replace:
            self.facts.delete_by_source(source_id)
        if not facts:
            return
        vectors = self.embedder.embed_documents([fact.statement for fact in facts])
        records = [
            (fact.fact_id, fact.statement, fact.payload(), vector)
            for fact, vector in zip(facts, vectors)
        ]
        self.facts.upsert(records)
        self.stats.facts_embedded += len(records)
        if self._stored_facts is not None:
            self._stored_facts.update(fact.fact_id for fact in facts)

    def _build_lexical_indexes(
        self, chunks: list[Chunk], facts: list[Fact], *, partial: bool, rebuild_facts: bool
    ) -> None:
        directory = self.config.bm25_dir
        if partial:
            self.log("[bm25] partial run: merging with the existing lexical index")

        existing_chunk_ids = {chunk.chunk_id for chunk in chunks}
        documents = [
            (chunk.chunk_id, f"{chunk.source.get('title', '')} {chunk.text}") for chunk in chunks
        ]
        if partial:
            previous = BM25Index.load(directory / CHUNK_BM25_FILE)
            if previous is not None:
                missing = [doc for doc in previous.document_ids if doc not in existing_chunk_ids]
                if missing:
                    stored = self.chunks.fetch(missing)
                    documents.extend(
                        (doc_id, f"{payload.get('title', '')} {payload.get('text', '')}")
                        for doc_id, payload in stored.items()
                    )
        chunk_index = BM25Index.build(documents)
        chunk_index.save(directory / CHUNK_BM25_FILE)
        fact_count: int | None = None

        # A run with fact extraction disabled must leave an existing fact index
        # alone rather than replacing it with an empty one. It may still hold the
        # whole picture -- cached facts are gathered whether or not this run was
        # asked to extract -- and when it does, writing it is what repairs an
        # index that an earlier run left behind.
        if rebuild_facts:
            fact_documents = [
                (fact.fact_id, f"{fact.statement} {' '.join(fact.entities)} {fact.qualifier}")
                for fact in facts
            ]
            if partial:
                previous_facts = BM25Index.load(directory / FACT_BM25_FILE)
                known = {fact.fact_id for fact in facts}
                if previous_facts is not None:
                    missing = [doc for doc in previous_facts.document_ids if doc not in known]
                    stored = self.facts.fetch(missing) if missing else {}
                    fact_documents.extend(
                        (
                            doc_id,
                            f"{payload.get('text', '')} {' '.join(payload.get('entities', []))} "
                            f"{payload.get('qualifier', '')}",
                        )
                        for doc_id, payload in stored.items()
                    )
            index = BM25Index.build(fact_documents)
            index.save(directory / FACT_BM25_FILE)
            fact_count = len(index)
        written = "facts left as they were" if fact_count is None else f"{fact_count} facts"
        self.log(f"[bm25] indexed {len(chunk_index)} chunks and {written}")


    def _build_evidence_graph(self, facts: list[Fact], *, partial: bool) -> None:
        """Keep the fact/entity/domain edges in step with the fact index.

        Derived from the same `all_facts` the lexical fact index is built from,
        and for the same reason: a derived index that falls behind the store it
        describes fails silently. The lexical fact index sat at 1,502 of 53,566
        facts once and nothing reported a problem, because both halves of a
        hybrid search return *something* whatever they hold.

        No model calls. A full run replaces the graph outright; a partial run
        replaces only the sources it actually walked, because the sources it
        skipped are not gone.
        """
        if not facts:
            return
        # Imported here rather than at module scope: the vocabulary lives with
        # the metadata policy, and ingestion has no other reason to depend on
        # the generation package.
        from dmm.generation.metadata import load_policy
        from dmm.retrieval.evidence_graph import (
            EvidenceGraph,
            GraphFact,
            vocabulary_from_policy,
        )

        policy_path = self.config.resolve(
            "metadata.objectives_file", "config/metadata_objectives.yaml"
        )
        if not policy_path.is_file():
            return
        vocabulary = vocabulary_from_policy(load_policy(policy_path))
        graph = EvidenceGraph(self.config.evidence_graph_path)
        try:
            if partial:
                graph.forget_sources({fact.source_id for fact in facts})
            else:
                graph.clear()
            written = graph.add(
                (
                    GraphFact(
                        fact_id=fact.fact_id,
                        source_id=fact.source_id,
                        chunk_id=fact.chunk_id,
                        category=fact.category,
                        entities=list(fact.entities),
                        text=fact.statement,
                    )
                    for fact in facts
                ),
                vocabulary,
            )
        finally:
            graph.close()
        self.log(
            f"[graph] {written['facts']} facts, {written['domain_links']} domain links"
        )


def load_indexes(config) -> tuple[BM25Index | None, BM25Index | None]:
    return (
        BM25Index.load(config.bm25_dir / CHUNK_BM25_FILE),
        BM25Index.load(config.bm25_dir / FACT_BM25_FILE),
    )

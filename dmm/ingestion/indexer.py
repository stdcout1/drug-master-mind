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
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

from dmm.ingestion.chunker import Chunk, chunk_transcript, embedding_text
from dmm.ingestion.fact_extractor import Fact, FactCache, FactExtractor
from dmm.ingestion.transcript_loader import Transcript, iter_transcripts
from dmm.models.embeddings import Embedder
from dmm.models.ollama_client import LocalLLM
from dmm.retrieval.bm25 import BM25Index
from dmm.retrieval.store import VectorStore, chunk_store, fact_store, open_client

MANIFEST_VERSION = 3
CHUNK_BM25_FILE = "chunks.bm25"
FACT_BM25_FILE = "facts.bm25"


@dataclass
class IngestStats:
    transcripts_seen: int = 0
    transcripts_indexed: int = 0
    transcripts_unchanged: int = 0
    transcripts_removed: int = 0
    chunks_total: int = 0
    chunks_embedded: int = 0
    facts_total: int = 0
    facts_embedded: int = 0
    embedding_cache_hits: int = 0
    errors: list[dict[str, str]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "transcripts_seen": self.transcripts_seen,
            "transcripts_indexed": self.transcripts_indexed,
            "transcripts_unchanged": self.transcripts_unchanged,
            "transcripts_removed": self.transcripts_removed,
            "chunks_total": self.chunks_total,
            "chunks_embedded": self.chunks_embedded,
            "facts_total": self.facts_total,
            "facts_embedded": self.facts_embedded,
            "embedding_cache_hits": self.embedding_cache_hits,
            "errors": self.errors,
        }


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": MANIFEST_VERSION, "videos": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"schema_version": MANIFEST_VERSION, "videos": {}}
    if data.get("schema_version") != MANIFEST_VERSION or not isinstance(data.get("videos"), dict):
        return {"schema_version": MANIFEST_VERSION, "videos": {}}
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
        if not directory.is_dir():
            raise FileNotFoundError(f"transcript directory not found: {directory}")

        want_facts = config.get("facts.enabled", True) if extract_facts is None else extract_facts
        manifest = load_manifest(config.manifest_path)
        settings = _settings_fingerprint(config, self.embedder.model)
        fact_settings = _fact_fingerprint(config)
        settings_changed = manifest.get("settings") != settings
        fact_settings_changed = manifest.get("fact_settings") != fact_settings
        if settings_changed and manifest.get("videos"):
            self.log("[ingest] chunking or embedding settings changed; reindexing every transcript")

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

        videos: dict[str, dict[str, Any]] = {}
        all_chunks: list[Chunk] = []
        all_facts: list[Fact] = []
        seen_paths = 0

        for path, transcript, error in iter_transcripts(directory):
            if limit is not None and seen_paths >= limit:
                break
            seen_paths += 1
            self.stats.transcripts_seen += 1
            if transcript is None:
                self.stats.errors.append({"path": str(path), "error": error or "unknown"})
                self.log(f"[skip] {path.name}: {error}")
                continue

            chunks = chunk_transcript(
                transcript,
                chunk_size=settings["chunk_size"],
                chunk_overlap=settings["chunk_overlap"],
                min_chunk_chars=settings["min_chunk_chars"],
                context_chars=settings["context_chars"],
            )
            all_chunks.extend(chunks)
            self.stats.chunks_total += len(chunks)

            previous = manifest["videos"].get(transcript.video_id)
            chunks_current = (
                previous is not None
                and not force
                and not settings_changed
                and previous.get("sha256") == transcript.sha256
                and previous.get("chunks_indexed")
            )
            facts_current = (
                chunks_current
                and not fact_settings_changed
                and bool(previous and previous.get("facts_indexed"))
            )

            record: dict[str, Any] = {
                "path": str(path).replace("\\", "/"),
                "sha256": transcript.sha256,
                "title": transcript.title,
                "chunk_count": len(chunks),
                "chunk_ids": [chunk.chunk_id for chunk in chunks],
                "chunks_indexed": True,
                "facts_indexed": bool(previous.get("facts_indexed")) if previous else False,
                "fact_count": int(previous.get("fact_count", 0)) if previous else 0,
                "indexed_at": previous.get("indexed_at") if previous else None,
            }

            if chunks_current:
                self.stats.transcripts_unchanged += 1
            else:
                self._index_chunks(transcript, chunks, replace=previous is not None)
                record["indexed_at"] = datetime.now(UTC).isoformat()
                self.stats.transcripts_indexed += 1

            if extractor is not None:
                if facts_current:
                    cached_facts = self._cached_facts(extractor, chunks)
                    all_facts.extend(cached_facts)
                    self.stats.facts_total += len(cached_facts)
                else:
                    facts = extractor.extract_many(chunks)
                    fact_cache.flush()
                    all_facts.extend(facts)
                    self.stats.facts_total += len(facts)
                    self._index_facts(transcript.video_id, facts, replace=previous is not None)
                    record["facts_indexed"] = True
                    record["fact_count"] = len(facts)
                    self.log(
                        f"[facts] {transcript.video_id}: {len(facts)} facts from {len(chunks)} chunks"
                    )

            videos[transcript.video_id] = record
            if self.stats.transcripts_seen % 25 == 0:
                self.log(
                    f"[ingest] {self.stats.transcripts_seen} transcripts, "
                    f"{self.stats.chunks_total} chunks, {self.stats.facts_total} facts"
                )

        removed = set(manifest["videos"]) - set(videos)
        if limit is None:
            for video_id in sorted(removed):
                self.chunks.delete_by_video(video_id)
                self.facts.delete_by_video(video_id)
                self.stats.transcripts_removed += 1
                self.log(f"[remove] transcript no longer present: {video_id}")
        else:
            # A partial run must not treat unvisited transcripts as deleted.
            for video_id in removed:
                videos[video_id] = manifest["videos"][video_id]

        self._build_lexical_indexes(
            all_chunks, all_facts, partial=limit is not None, rebuild_facts=extractor is not None
        )

        self.stats.embedding_cache_hits = self.embedder.cache_hit_count
        manifest.update(
            {
                "schema_version": MANIFEST_VERSION,
                "generated_at": datetime.now(UTC).isoformat(),
                "settings": settings,
                "fact_settings": fact_settings if extractor is not None else manifest.get("fact_settings"),
                "embedding_dimensions": self.embedder.dimensions,
                "videos": videos,
                "stats": self.stats.as_dict(),
            }
        )
        save_manifest(self.config.manifest_path, manifest)
        return self.stats

    # -- helpers ----------------------------------------------------------
    def _cached_facts(self, extractor: FactExtractor, chunks: list[Chunk]) -> list[Fact]:
        facts: list[Fact] = []
        for chunk in chunks:
            if extractor.cache.get(chunk.video_id, chunk.chunk_id) is not None:
                facts.extend(extractor.extract(chunk))
        return facts

    def _index_chunks(self, transcript: Transcript, chunks: list[Chunk], *, replace: bool) -> None:
        if replace:
            # Content-addressed IDs change when text changes, so stale points
            # from a previous version of this transcript must go explicitly.
            self.chunks.delete_by_video(transcript.video_id)
        if not chunks:
            return
        vectors = self.embedder.embed_documents([embedding_text(chunk) for chunk in chunks])
        records = [
            (chunk.chunk_id, chunk.text, chunk.payload(), vector)
            for chunk, vector in zip(chunks, vectors)
        ]
        self.chunks.upsert(records)
        self.stats.chunks_embedded += len(records)

    def _index_facts(self, video_id: str, facts: list[Fact], *, replace: bool) -> None:
        if replace:
            self.facts.delete_by_video(video_id)
        if not facts:
            return
        vectors = self.embedder.embed_documents([fact.statement for fact in facts])
        records = [
            (fact.fact_id, fact.statement, fact.payload(), vector)
            for fact, vector in zip(facts, vectors)
        ]
        self.facts.upsert(records)
        self.stats.facts_embedded += len(records)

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
        BM25Index.build(documents).save(directory / CHUNK_BM25_FILE)

        # A run with fact extraction disabled must leave an existing fact index
        # alone rather than replacing it with an empty one.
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
            BM25Index.build(fact_documents).save(directory / FACT_BM25_FILE)
        self.log(f"[bm25] indexed {len(documents)} chunks and {len(facts)} facts")


def load_indexes(config) -> tuple[BM25Index | None, BM25Index | None]:
    return (
        BM25Index.load(config.bm25_dir / CHUNK_BM25_FILE),
        BM25Index.load(config.bm25_dir / FACT_BM25_FILE),
    )

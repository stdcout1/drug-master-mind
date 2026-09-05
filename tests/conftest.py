"""Test fixtures.

Tests run without Ollama. Qdrant is real but embedded, so the storage layer is
exercised for what it is rather than mocked away; the models are replaced by
deterministic stand-ins.

``BlindEmbedder`` is the important one. It strips digits and punctuation before
hashing, which makes ``IGF-1`` and ``IGF-2`` embed identically. That is a
deliberate caricature of a real embedding model's weakness with exact
identifiers, and it is what lets the tests prove the lexical channel is
carrying its share of the work rather than riding along.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Sequence

import pytest

from dmm.config import load_config
from dmm.ingestion.indexer import Indexer, load_indexes
from dmm.retrieval.hybrid_retriever import HybridRetriever
from dmm.retrieval.store import chunk_store, fact_store, open_client

DIMENSIONS = 64


def _hash_vector(tokens: Sequence[str], dimensions: int = DIMENSIONS) -> list[float]:
    vector = [0.0] * dimensions
    for token in tokens:
        digest = hashlib.md5(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        vector[0] = 1.0
        return vector
    return [value / norm for value in vector]


class BlindEmbedder:
    """Bag-of-words hashing embedder that cannot see digits or hyphens."""

    model = "test-blind-embedder"

    def __init__(self) -> None:
        self.api_call_count = 0
        self.cache_hit_count = 0
        self.document_calls: list[list[str]] = []

    @property
    def dimensions(self) -> int:
        return DIMENSIONS

    def _tokens(self, text: str) -> list[str]:
        words = re.findall(r"[a-z]+", text.lower())
        return [word for word in words if len(word) > 2]

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.api_call_count += 1
        return [_hash_vector(self._tokens(text)) for text in texts]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.document_calls.append(list(texts))
        return self._embed(texts)

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


class ScriptedLLM:
    """Stands in for :class:`dmm.models.ollama_client.LocalLLM`.

    ``structured`` answers are chosen by matching a substring of the prompt, so a
    test scripts only the stages it cares about and everything else falls through
    to a harmless default.
    """

    def __init__(
        self,
        structured_routes: Sequence[tuple[str, Any]] = (),
        text_response: str = "### Findings\n\nThe corpus describes the compound.",
    ) -> None:
        self.structured_routes = list(structured_routes)
        self.text_response = text_response
        self.call_count = 0
        self.structured_prompts: list[str] = []
        self.text_prompts: list[str] = []
        self.context_window = 32768

    def structured(self, model, prompt, schema, *, default=None, **kwargs) -> dict[str, Any]:
        self.call_count += 1
        self.structured_prompts.append(prompt)
        for marker, response in self.structured_routes:
            if marker in prompt:
                return response(prompt) if callable(response) else response
        return default if default is not None else {}

    def complete(self, model, prompt, **kwargs) -> str:
        self.call_count += 1
        self.text_prompts.append(prompt)
        return self.text_response(prompt) if callable(self.text_response) else self.text_response


def write_transcript(
    directory: Path,
    video_id: str,
    title: str,
    segment_texts: Sequence[str],
    *,
    drugs: Sequence[str] = (),
    topics: Sequence[str] = (),
    segment_seconds: float = 30.0,
) -> Path:
    """Write a transcript JSON matching what ``pipeline.py`` produces."""
    segments = [
        {
            "id": f"S{index:06d}",
            "start": index * segment_seconds,
            "end": (index + 1) * segment_seconds,
            "text": text,
        }
        for index, text in enumerate(segment_texts)
    ]
    record = {
        "id": video_id,
        "title": title,
        "description": "",
        "channel": "TestChannel",
        "uploader": "TestChannel",
        "upload_date": "20240101",
        "duration": int(len(segments) * segment_seconds),
        "webpage_url": f"https://example.invalid/watch?v={video_id}",
        "summary": {
            "executive_summary": f"A discussion titled {title}.",
            "topics": list(topics),
            "drugs_mentioned": list(drugs),
            "source_value": "test",
            "topic_spans": [],
            "key_points": [],
            "model": "test",
            "chunk_count": "1",
        },
        "transcription": {"model": "test", "language": "en", "language_probability": 1.0},
        "text": " ".join(segment_texts),
        "segments": segments,
    }
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{video_id}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def ingest(config, embedder, llm=None, **kwargs):
    indexer = Indexer(
        config, embedder=embedder, llm=llm or ScriptedLLM(), log=lambda message: None
    )
    try:
        return indexer.ingest(**kwargs)
    finally:
        indexer.close()


@contextlib.contextmanager
def open_retriever(config, embedder, *, use_lexical: bool = True):
    """Open a retriever over an already-ingested corpus.

    Embedded Qdrant holds an exclusive lock on its directory, so the client must
    be closed before another one can open the same path.
    """
    chunk_index, fact_index = load_indexes(config)
    client = open_client(config)
    try:
        facts = fact_store(client, config)
        yield HybridRetriever(
            embedder=embedder,
            chunk_store=chunk_store(client, config),
            fact_store=facts if facts.exists() else None,
            chunk_index=chunk_index if use_lexical else None,
            fact_index=fact_index if use_lexical else None,
            config=config,
        )
    finally:
        client.close()


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "transcripts").mkdir()
    (tmp_path / "config").mkdir()
    (tmp_path / "PED.md").write_text(
        "# PED User Goals\n\n"
        "Readers pursuing growth hormone protocols generally want high IGF-1 signalling.\n"
        "They also watch hematocrit, HDL, and blood pressure.\n",
        encoding="utf-8",
    )
    return tmp_path


@pytest.fixture
def config(workspace: Path):
    sections = """
sections:
  - id: overview
    heading: Overview
    seeds_drug_context: true
    objective: What the substance is and why it comes up.
    seed_queries:
      - "{drug}"
  - id: mechanism
    heading: How It Works
    objective: The mechanistic chain from molecular target to whole-body effect.
    seed_queries:
      - "{drug} mechanism of action"
"""
    (workspace / "config" / "report_sections.yaml").write_text(sections, encoding="utf-8")
    # Point at a config file that does not exist so the test depends only on the
    # in-code defaults plus these overrides, never on the repository's own YAML.
    return load_config(
        workspace / "config" / "pipeline.yaml",
        {
            "corpus": {
                "transcripts_dir": str(workspace / "transcripts"),
                "ped_context": str(workspace / "PED.md"),
                # Transcripts only by default. A test that wants another source
                # enables it explicitly, which keeps every pre-existing test
                # measuring transcript behaviour and nothing else -- and stops
                # them silently ingesting the repository's real 434-compound
                # catalog.
                "catalog_dir": str(workspace / "catalog"),
                "index_catalog": False,
                "index_wiki": False,
            },
            "chunking": {
                "chunk_size": 300,
                "chunk_overlap": 100,
                "min_chunk_chars": 40,
                "context_chars": 200,
            },
            "storage": {
                "root": str(workspace / "storage"),
                "qdrant": {"mode": "local", "path": str(workspace / "storage" / "qdrant")},
            },
            "facts": {"enabled": False},
            "retrieval": {
                "dense_top_k": 5,
                "lexical_top_k": 5,
                "fact_dense_top_k": 5,
                "fact_lexical_top_k": 5,
                "entity_top_k": 3,
                "final_rerank_k": 20,
                "max_coverage_iterations": 1,
            },
            # The real spelling policy, by absolute path so the suite does not
            # depend on the working directory. Unlike report_sections.yaml this
            # is not stubbed: its ester vocabulary, its unit spellings and its
            # animal-term list are the behaviour under test, and a test that
            # supplied its own would stop noticing if somebody emptied the real
            # one.
            "metadata": {
                "objectives_file": str(
                    Path(__file__).resolve().parents[1] / "config" / "metadata_objectives.yaml"
                )
            },
            "report": {
                "sections_file": str(workspace / "config" / "report_sections.yaml"),
                "output_dir": str(workspace / "drafts"),
                "dossier_dir": str(workspace / "drafts" / "source-dossiers"),
            },
            "debug": {"save_intermediate_results": True, "dir": str(workspace / "debug")},
        },
    )


@pytest.fixture
def embedder() -> BlindEmbedder:
    return BlindEmbedder()


@pytest.fixture
def chunk_store_with_vectors(tmp_path):
    """A real embedded Qdrant collection with known vectors in it.

    Deliberately not a mock. The property under test is that two code paths
    agree against the *store*, and a stand-in that returns what it was told to
    return would assert nothing about that.
    """
    from dmm.config import load_config
    from dmm.retrieval.store import chunk_store, open_client

    config = load_config(None)
    config.data.setdefault("storage", {})["root"] = str(tmp_path / "storage")
    config.data["storage"].setdefault("qdrant", {})["path"] = str(tmp_path / "storage" / "qdrant")
    config.data["storage"]["qdrant"]["mode"] = "local"

    store = chunk_store(open_client(config), config)
    rows = {
        "chunk-a": [1.0, 0.0, 0.0],
        "chunk-b": [0.0, 1.0, 0.0],
        "chunk-c": [0.0, 0.0, 1.0],
        "chunk-d": [0.7, 0.7, 0.0],
        "chunk-e": [0.5, 0.5, 0.7],
    }
    store.upsert([
        (doc_id, f"text for {doc_id}", {"chunk_id": doc_id, "source_id": "s1"}, vector)
        for doc_id, vector in rows.items()
    ])
    return store, list(rows)

"""Qdrant-backed vector storage, wrapped for idempotent writes.

Qdrant runs embedded against a directory on disk by default, so the index
persists between runs with no server, no container, and no API key. Setting
``storage.qdrant.mode: server`` points the same code at a running Qdrant.

Point IDs are derived deterministically from content-addressed chunk and fact
IDs, which is what makes re-ingestion an upsert rather than a duplicate insert.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.types import VectorStoreQuery
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

POINT_NAMESPACE = uuid.UUID("6f1d8b1e-0f1b-4a3f-9a5f-0a2d1c3b4e5f")


def point_id(kind: str, identifier: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, f"dmm:{kind}:{identifier}"))


@dataclass
class StoredHit:
    doc_id: str
    score: float
    payload: dict[str, Any]
    rank: int = 0


class VectorStore:
    """One Qdrant collection plus the embedding model that populates it."""

    def __init__(self, client: QdrantClient, collection: str, *, id_key: str, kind: str) -> None:
        self.client = client
        self.collection = collection
        self.id_key = id_key
        self.kind = kind
        self._store: QdrantVectorStore | None = None

    @property
    def store(self) -> QdrantVectorStore:
        if self._store is None:
            self._store = QdrantVectorStore(collection_name=self.collection, client=self.client)
        return self._store

    def exists(self) -> bool:
        try:
            return self.client.collection_exists(self.collection)
        except Exception:  # noqa: BLE001 - treat any probe failure as "not ready"
            return False

    def count(self) -> int:
        if not self.exists():
            return 0
        return int(self.client.count(self.collection, exact=True).count)

    def upsert(self, records: Sequence[tuple[str, str, dict[str, Any], Sequence[float]]]) -> int:
        """``records`` are ``(doc_id, text, payload, vector)`` tuples."""
        if not records:
            return 0
        nodes = []
        for doc_id, text, payload, vector in records:
            node = TextNode(id_=point_id(self.kind, doc_id), text=text, metadata=dict(payload))
            node.embedding = list(vector)
            # Metadata is provenance, not prose: excluding it from the LLM and
            # embedding views keeps a retrieved passage's text as spoken.
            node.excluded_llm_metadata_keys = list(payload.keys())
            node.excluded_embed_metadata_keys = list(payload.keys())
            nodes.append(node)
        self.store.add(nodes)
        return len(nodes)

    def delete_by_source(self, source_id: str) -> None:
        if not self.exists():
            return
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="source_id", match=models.MatchValue(value=source_id))]
                )
            ),
        )

    def delete_ids(self, doc_ids: Iterable[str]) -> None:
        ids = [point_id(self.kind, doc_id) for doc_id in doc_ids]
        if not ids or not self.exists():
            return
        self.client.delete(collection_name=self.collection, points_selector=models.PointIdsList(points=ids))

    def known_ids(self) -> set[str]:
        """Every ``id_key`` value currently stored, for manifest reconciliation."""
        if not self.exists():
            return set()
        found: set[str] = set()
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                limit=2048,
                offset=offset,
                with_payload=[self.id_key],
                with_vectors=False,
            )
            for point in points:
                value = (point.payload or {}).get(self.id_key)
                if value:
                    found.add(str(value))
            if offset is None:
                break
        return found

    def iter_payloads(self, batch: int = 2048) -> Iterable[dict[str, Any]]:
        """Every stored payload, in scroll order.

        What makes the evidence graph buildable from what is *indexed* rather
        than from a re-extraction: the facts are already here, with their entity
        labels on them.
        """
        if not self.exists():
            return
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                limit=batch,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                yield dict(point.payload or {})
            if offset is None:
                break

    def search(self, vector: Sequence[float], top_k: int) -> list[StoredHit]:
        if not self.exists() or top_k <= 0:
            return []
        result = self.store.query(
            VectorStoreQuery(query_embedding=list(vector), similarity_top_k=top_k)
        )
        hits: list[StoredHit] = []
        similarities = result.similarities or []
        for rank, node in enumerate(result.nodes or []):
            payload = dict(node.metadata or {})
            doc_id = str(payload.get(self.id_key) or node.node_id)
            score = float(similarities[rank]) if rank < len(similarities) else 0.0
            hits.append(StoredHit(doc_id=doc_id, score=score, payload=payload, rank=rank))
        return hits

    def fetch(self, doc_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        if not doc_ids or not self.exists():
            return {}
        ids = [point_id(self.kind, doc_id) for doc_id in doc_ids]
        records = self.client.retrieve(self.collection, ids=ids, with_payload=True, with_vectors=False)
        out: dict[str, dict[str, Any]] = {}
        for record in records:
            payload = dict(record.payload or {})
            key = payload.get(self.id_key)
            if key:
                out[str(key)] = payload
        return out


def open_client(config) -> QdrantClient:
    mode = str(config.get("storage.qdrant.mode", "local")).lower()
    if mode == "server":
        return QdrantClient(url=config.get("storage.qdrant.url", "http://localhost:6333"))
    path = config.resolve("storage.qdrant.path", "storage/qdrant")
    path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(path))


def chunk_store(client: QdrantClient, config) -> VectorStore:
    return VectorStore(
        client,
        str(config.get("storage.qdrant.chunk_collection", "transcript_chunks")),
        id_key="chunk_id",
        kind="chunk",
    )


def fact_store(client: QdrantClient, config) -> VectorStore:
    return VectorStore(
        client,
        str(config.get("storage.qdrant.fact_collection", "atomic_facts")),
        id_key="fact_id",
        kind="fact",
    )


def hype_store(client: QdrantClient, config) -> VectorStore:
    """Hypothetical questions written about facts, in a collection of their own.

    Separate from the facts rather than mixed in with them, for two reasons. A
    question is not a fact and must never be returned as one, and keeping the
    vectors apart means the direct fact-dense channel's ranking is exactly what
    it was before this existed -- which is what allows the HyPE channel's
    contribution to be measured rather than assumed.
    """
    return VectorStore(
        client,
        str(config.get("storage.qdrant.hype_collection", "fact_questions")),
        id_key="question_id",
        kind="hype",
    )

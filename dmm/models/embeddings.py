"""Local embeddings with an on-disk cache.

The cache is keyed by (model, prompt-prefix, text) so re-running ingestion or
regenerating a report never re-embeds text that has not changed. This is what
makes "adding one transcript costs one transcript" true in practice.
"""

from __future__ import annotations

import hashlib
import sqlite3
import struct
from pathlib import Path
from typing import Iterable, Sequence

from ollama import Client


class EmbeddingError(RuntimeError):
    pass


def _pack(vector: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def _unpack(blob: bytes) -> list[float]:
    return list(struct.unpack(f"<{len(blob) // 4}f", blob))


class EmbeddingCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path))
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector BLOB NOT NULL)"
        )
        self._conn.commit()

    def get_many(self, keys: Sequence[str]) -> dict[str, list[float]]:
        found: dict[str, list[float]] = {}
        for start in range(0, len(keys), 500):
            window = keys[start : start + 500]
            placeholders = ",".join("?" * len(window))
            rows = self._conn.execute(
                f"SELECT key, vector FROM embeddings WHERE key IN ({placeholders})", window
            ).fetchall()
            for key, blob in rows:
                found[key] = _unpack(blob)
        return found

    def put_many(self, items: Iterable[tuple[str, Sequence[float]]]) -> None:
        self._conn.executemany(
            "INSERT OR REPLACE INTO embeddings (key, vector) VALUES (?, ?)",
            [(key, _pack(vector)) for key, vector in items],
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


class Embedder:
    """Batched local embedding through Ollama."""

    def __init__(
        self,
        *,
        host: str,
        model: str,
        batch_size: int = 24,
        document_prefix: str = "",
        query_prefix: str = "",
        request_timeout: int = 900,
        cache_path: Path | None = None,
        dimensions: int | None = None,
    ) -> None:
        self.model = model
        self.batch_size = max(1, batch_size)
        self.document_prefix = document_prefix or ""
        self.query_prefix = query_prefix or ""
        self._client = Client(host=host, timeout=request_timeout)
        self._cache = EmbeddingCache(cache_path) if cache_path else None
        self._dimensions = dimensions
        self.api_call_count = 0
        self.cache_hit_count = 0

    @classmethod
    def from_config(cls, config) -> "Embedder":
        cache_path = config.embedding_cache_path if config.get("embedding.cache", True) else None
        return cls(
            host=config.get("llm.host", "http://localhost:11434"),
            model=config.require("embedding.model"),
            batch_size=int(config.get("embedding.batch_size", 24)),
            document_prefix=config.get("embedding.document_prefix", "") or "",
            query_prefix=config.get("embedding.query_prefix", "") or "",
            request_timeout=int(config.get("llm.request_timeout", 900)),
            cache_path=cache_path,
            dimensions=config.get("embedding.dimensions"),
        )

    @property
    def dimensions(self) -> int:
        if self._dimensions is None:
            self._dimensions = len(self._embed_uncached([f"{self.query_prefix}dimension probe"])[0])
        return self._dimensions

    def _key(self, prefix: str, text: str) -> str:
        digest = hashlib.sha256(f"{self.model}\x00{prefix}\x00{text}".encode("utf-8")).hexdigest()
        return digest

    def _embed_uncached(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            window = list(texts[start : start + self.batch_size])
            response = self._client.embed(model=self.model, input=window)
            self.api_call_count += 1
            embeddings = response.get("embeddings") if isinstance(response, dict) else response.embeddings
            if not embeddings or len(embeddings) != len(window):
                raise EmbeddingError(
                    f"embedding model {self.model!r} returned {len(embeddings or [])} vectors for {len(window)} inputs"
                )
            vectors.extend([list(item) for item in embeddings])
        return vectors

    def _embed(self, texts: Sequence[str], prefix: str) -> list[list[float]]:
        if not texts:
            return []
        keys = [self._key(prefix, text) for text in texts]
        cached = self._cache.get_many(keys) if self._cache else {}
        self.cache_hit_count += len(cached)

        pending_index = [index for index, key in enumerate(keys) if key not in cached]
        fresh: dict[str, list[float]] = {}
        if pending_index:
            payload = [f"{prefix}{texts[index]}" for index in pending_index]
            computed = self._embed_uncached(payload)
            for index, vector in zip(pending_index, computed):
                fresh[keys[index]] = vector
            if self._cache:
                self._cache.put_many(fresh.items())

        merged = {**cached, **fresh}
        if self._dimensions is None and merged:
            self._dimensions = len(next(iter(merged.values())))
        return [merged[key] for key in keys]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, self.document_prefix)

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, self.query_prefix)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], self.query_prefix)[0]

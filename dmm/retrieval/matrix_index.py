"""Dense search as one matmul instead of one call per query.

The shipped path asks the vector store for one query's neighbours at a time.
Measured on the live corpus, a single `VectorStore.search` against the 168,069
fact collection costs 454.5 ms, of which about 33.6 ms is the arithmetic: a
numpy pass over the same 516 MB matrix. **93% of the call is the machinery
around the scan rather than the scan.** Doing 1,335 of those per report means
re-reading the same matrix 1,335 times — 689 GB of memory traffic to perform
0.34 TFLOP of work.

This holds the vectors as one array and scores a whole query list against them
in a single matmul. Measured with `work/batched_dense_spike.py`: 50 queries in
0.74s against 50.9s, a 68.7x speedup, returning the same top-10 as a set on 49
of 50 queries with a mean overlap of 99.8%.

**It is exact.** No approximation, no index structure, no recall parameter —
the same exhaustive comparison the store already performs, arranged so the
matrix is read once per batch instead of once per query. That is what made this
preferable to deploying a Qdrant server with an HNSW index, which would have
been faster still and *approximate*, and would have put a silent ranking change
underneath a corpus whose whole value is that every claim traces to a source.
See `TODO.md` item 6a.

The one deliberate difference from the path it replaces is tie order. Where two
documents score identically the store returned them in whatever order its scan
produced, which is specified nowhere; this sorts them by id. On the live corpus
that accounted for every one of the 21 reorderings observed, each with a score
gap of exactly zero.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from dmm.retrieval.store import StoredHit


class MatrixDenseIndex:
    """Every vector in one array, searched by matmul.

    ``vectors`` is ``(n, d)`` and ``ids[i]`` names row ``i``. Rows are stored
    normalised so a search is a dot product; a zero row stays zero and scores
    zero against everything rather than producing a NaN that would sort
    unpredictably.
    """

    def __init__(
        self,
        vectors: np.ndarray,
        ids: Sequence[str],
        *,
        payloads: Mapping[str, dict[str, Any]] | None = None,
    ) -> None:
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError(f"vectors must be 2-dimensional, got shape {matrix.shape}")
        if matrix.shape[0] != len(ids):
            raise ValueError(f"{matrix.shape[0]} vectors against {len(ids)} ids")
        self.ids = list(ids)
        self.payloads = dict(payloads or {})
        self.dimensions = int(matrix.shape[1]) if matrix.size or matrix.shape[1] else 0
        self.matrix = _normalize_rows(matrix)
        # Ties are broken by id, and the comparison is done once here rather
        # than per query: `argsort` on this puts equal scores in id order for
        # free, because the row order already is id order within a tie group.
        self._tie_rank = np.argsort(np.argsort(np.asarray(self.ids, dtype=object), kind="stable"))

    def __len__(self) -> int:
        return len(self.ids)

    def search(self, vector: Sequence[float], top_k: int) -> list[StoredHit]:
        """One query's neighbours, ordered by score then by id."""
        return self.search_batch([vector], top_k)[0]

    def search_batch(
        self, vectors: Sequence[Sequence[float]], top_k: int
    ) -> list[list[StoredHit]]:
        """Every query's neighbours, scored in one matmul.

        Identical to calling :meth:`search` per query — the tests assert that
        directly — so a caller may batch purely for speed and reason about the
        result one query at a time.
        """
        if top_k <= 0 or not len(self):
            return [[] for _ in vectors]

        queries = np.asarray(vectors, dtype=np.float32)
        if queries.ndim == 1:
            queries = queries[None, :]
        if queries.shape[1] != self.dimensions:
            raise ValueError(
                f"query has {queries.shape[1]} dimensions, index has {self.dimensions}"
            )

        scores = _normalize_rows(queries) @ self.matrix.T
        wanted = min(top_k, len(self))

        results: list[list[StoredHit]] = []
        for row in scores:
            # Partition to the candidates, then sort only those: the full sort
            # is what makes a naive implementation slower than the store it
            # replaces once the collection is large.
            if wanted < len(self):
                candidates = np.argpartition(-row, wanted - 1)[:wanted]
            else:
                candidates = np.arange(len(self))
            order = np.lexsort((self._tie_rank[candidates], -row[candidates]))
            chosen = candidates[order]
            results.append([
                StoredHit(
                    doc_id=self.ids[position],
                    score=float(row[position]),
                    payload=dict(self.payloads.get(self.ids[position], {})),
                    rank=rank,
                )
                for rank, position in enumerate(chosen)
            ])
        return results


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Unit rows, leaving a zero row as zero.

    The collection is written with cosine distance, so a raw dot product would
    rank by vector length and quietly prefer whatever happens to embed large.
    """
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0.0, 1.0, norms)


def index_from_store(store, *, batch: int = 2048, with_payloads: bool = False) -> MatrixDenseIndex:
    """Read a whole collection into one matrix.

    Scrolled out of the live collection rather than parsed off disk, so the
    vectors are exactly the ones the store would have searched -- reading the
    on-disk format directly would put a second assumption under the comparison.

    **Keyed on ``payload[id_key]``, not on the Qdrant point id.**
    ``VectorStore.search`` returns the former as its ``doc_id``, and the spike
    that measured this feature keyed on the latter first: every query then
    compared two different namespaces and read as a total disagreement, which
    looked exactly like the feature being broken. The two ids are both strings
    and never equal, so nothing louder than a wrong answer announces the
    mistake.
    """
    ids: list[str] = []
    rows: list[np.ndarray] = []
    payloads: dict[str, dict[str, Any]] = {}
    if not store.exists():
        return MatrixDenseIndex(np.zeros((0, 0), dtype=np.float32), [])

    id_key = store.id_key
    offset = None
    while True:
        points, offset = store.client.scroll(
            collection_name=store.collection,
            limit=batch,
            offset=offset,
            with_payload=True if with_payloads else [id_key],
            with_vectors=True,
        )
        for point in points:
            vector = point.vector
            if isinstance(vector, dict):
                # Named vectors: llama-index writes a single unnamed default.
                vector = next(iter(vector.values()), None)
            if vector is None:
                continue
            payload = dict(point.payload or {})
            doc_id = str(payload.get(id_key) or point.id)
            ids.append(doc_id)
            rows.append(np.asarray(vector, dtype=np.float32))
            if with_payloads:
                payloads[doc_id] = payload
        if offset is None:
            break

    if not rows:
        return MatrixDenseIndex(np.zeros((0, 0), dtype=np.float32), [])
    return MatrixDenseIndex(np.vstack(rows), ids, payloads=payloads or None)

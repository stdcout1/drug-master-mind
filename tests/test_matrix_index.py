"""The batched dense read path.

Measured on the live corpus before this existed (`work/batched_dense_spike.py`):
50 real queries against 168,069 facts took 50.9s one at a time through
`VectorStore.search` and 0.74s as a single matmul — 68.7x — while returning the
same top-10 as a set on 49 of 50, with every reordering proven to be an exact
tie (score gap 0.000e+00) and the largest score difference on any shared
document 2.383e-07, about two float32 ulp.

So the arithmetic is not in question. What these tests pin is the part that is:
that the batched path is a *drop-in* for the per-query one, and that where the
old path was silently arbitrary — tie order — the new one is specified.
"""

from __future__ import annotations

import numpy as np
import pytest

from dmm.retrieval.matrix_index import MatrixDenseIndex, index_from_store


def index(rows: dict[str, list[float]]) -> MatrixDenseIndex:
    ids = list(rows)
    return MatrixDenseIndex(np.asarray([rows[i] for i in ids], dtype=np.float32), ids)


def test_hits_come_back_ordered_by_descending_score():
    idx = index({
        "far": [1.0, 0.0],
        "near": [0.9, 0.44],
        "exact": [0.0, 1.0],
    })
    hits = idx.search([0.0, 1.0], 3)

    assert [hit.doc_id for hit in hits] == ["exact", "near", "far"]
    assert hits[0].score > hits[1].score > hits[2].score


def test_rank_is_zero_based_and_sequential():
    idx = index({"a": [1.0, 0.0], "b": [0.0, 1.0], "c": [0.7, 0.7]})

    assert [hit.rank for hit in idx.search([1.0, 0.0], 3)] == [0, 1, 2]


def test_a_tie_is_broken_by_doc_id_so_the_order_is_specified():
    """The one place this is deliberately not a drop-in, and it is an improvement.

    On the live corpus 21 of 50 queries came back reordered against the shipped
    path, and every one was an exact tie — score gap 0.000e+00. The old path
    ordered those by whatever the scan happened to produce, which is written
    down nowhere. Rank feeds RRF fusion (`weight / (fusion_k + rank + 1)`), so a
    tie ordered differently does move a fused score; it should at least move it
    the same way twice.
    """
    idx = index({"zulu": [1.0, 0.0], "alpha": [1.0, 0.0], "mike": [1.0, 0.0]})

    assert [hit.doc_id for hit in idx.search([1.0, 0.0], 3)] == ["alpha", "mike", "zulu"]


def test_the_same_query_twice_returns_the_same_order():
    idx = index({f"d{n}": [1.0, 0.0] for n in range(20)})

    assert idx.search([1.0, 0.0], 5) == idx.search([1.0, 0.0], 5)


def test_asking_for_more_than_the_index_holds_returns_what_there_is():
    idx = index({"a": [1.0, 0.0], "b": [0.0, 1.0]})

    assert len(idx.search([1.0, 0.0], 10)) == 2


def test_a_non_positive_top_k_returns_nothing():
    idx = index({"a": [1.0, 0.0]})

    assert idx.search([1.0, 0.0], 0) == []
    assert idx.search([1.0, 0.0], -1) == []


def test_an_empty_index_returns_nothing_rather_than_raising():
    empty = MatrixDenseIndex(np.zeros((0, 2), dtype=np.float32), [])

    assert empty.search([1.0, 0.0], 5) == []
    assert len(empty) == 0


def test_scores_are_cosine_so_magnitude_does_not_rank():
    """A long vector and a short one pointing the same way are equally similar.

    The collection is written with cosine distance, so a batched scorer that
    used a raw dot product would rank by length and quietly prefer whichever
    documents happen to embed large.
    """
    idx = index({"short": [0.1, 0.0], "long": [50.0, 0.0]})
    hits = idx.search([2.0, 0.0], 2)

    assert hits[0].score == pytest.approx(1.0, abs=1e-6)
    assert hits[1].score == pytest.approx(1.0, abs=1e-6)


def test_a_batch_returns_exactly_what_the_queries_return_one_at_a_time():
    """The whole point: batching is an efficiency, never a difference."""
    idx = index({
        "a": [1.0, 0.0], "b": [0.0, 1.0], "c": [0.7, 0.7], "d": [-1.0, 0.0],
    })
    queries = [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]]

    assert idx.search_batch(queries, 3) == [idx.search(q, 3) for q in queries]


def test_a_zero_vector_query_does_not_divide_by_zero():
    idx = index({"a": [1.0, 0.0], "b": [0.0, 1.0]})

    hits = idx.search([0.0, 0.0], 2)

    assert len(hits) == 2
    assert all(np.isfinite(hit.score) for hit in hits)


def test_a_stored_zero_vector_does_not_divide_by_zero():
    idx = index({"real": [1.0, 0.0], "degenerate": [0.0, 0.0]})

    hits = idx.search([1.0, 0.0], 2)

    assert [hit.doc_id for hit in hits] == ["real", "degenerate"]
    assert all(np.isfinite(hit.score) for hit in hits)


def test_a_query_of_the_wrong_width_is_refused_rather_than_broadcast():
    """numpy would happily broadcast some mismatches into a silent wrong answer."""
    idx = index({"a": [1.0, 0.0]})

    with pytest.raises(ValueError):
        idx.search([1.0, 0.0, 0.0], 1)


def test_hits_carry_the_payload_when_one_is_known():
    idx = MatrixDenseIndex(
        np.asarray([[1.0, 0.0]], dtype=np.float32),
        ["a"],
        payloads={"a": {"text": "a fact about trenbolone"}},
    )

    assert idx.search([1.0, 0.0], 1)[0].payload == {"text": "a fact about trenbolone"}


def test_a_hit_without_a_known_payload_carries_an_empty_one():
    """Hydration fills these in from the store; the shape has to be right first."""
    idx = index({"a": [1.0, 0.0]})

    assert idx.search([1.0, 0.0], 1)[0].payload == {}


# -- built from a real collection --------------------------------------------
def test_it_is_built_from_the_store_and_keys_on_the_payload_id(chunk_store_with_vectors):
    """The id namespace is the bug this test exists to prevent.

    `VectorStore.search` returns `payload[id_key]` as its `doc_id`, while a
    scroll yields Qdrant's own point id. The spike that measured this feature
    keyed the matrix on the point id first, and every query came back as a total
    disagreement -- a confident wrong answer to the only question it was asking.
    """
    store, expected_ids = chunk_store_with_vectors

    idx = index_from_store(store)

    assert len(idx) == len(expected_ids)
    assert set(idx.ids) == set(expected_ids)


def test_the_batched_index_returns_what_the_store_returns(chunk_store_with_vectors):
    """The property the whole feature rests on, against the real store.

    Not a mock: this builds a genuine embedded Qdrant collection, searches it
    both ways and compares. Where the two disagree they must disagree only by
    tie order -- so the sets match and the scores match to float precision.
    """
    store, _ = chunk_store_with_vectors
    idx = index_from_store(store)
    queries = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.7]]

    for query in queries:
        shipped = store.search(query, 3)
        batched = idx.search(query, 3)

        assert {h.doc_id for h in shipped} == {h.doc_id for h in batched}
        by_id = {h.doc_id: h.score for h in shipped}
        for hit in batched:
            assert hit.score == pytest.approx(by_id[hit.doc_id], abs=1e-5)

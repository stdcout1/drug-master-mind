"""Hybrid retrieval: multiple queries, union, deduplication, channel independence."""

from __future__ import annotations

from dmm.retrieval.hybrid_retriever import (
    Evidence,
    RetrievalRun,
    merge_runs,
    select_evidence,
)

from tests.conftest import ingest, open_retriever, write_transcript


def seed(workspace):
    write_transcript(
        workspace / "transcripts",
        "va",
        "Metformin metabolic effects",
        [
            "Metformin acts on hepatic gluconeogenesis and lowers fasting glucose over weeks. " * 2,
            "Gastrointestinal upset is the usual complaint when people start taking it. " * 2,
        ],
        drugs=["metformin"],
    )
    write_transcript(
        workspace / "transcripts",
        "vb",
        "Growth hormone questions",
        [
            "Somebody asked about growth hormone protocols and recovery between sessions. " * 2,
            "He mentioned in passing that metformin may blunt IGF-1 signalling. " * 2,
            "Then the conversation moved on to sleep quality and training volume. " * 2,
        ],
        drugs=["growth hormone", "metformin"],
    )
    write_transcript(
        workspace / "transcripts",
        "vc",
        "Bloodwork basics",
        [
            "Hematocrit and HDL are the two markers that come up most often. " * 2,
            "AMPK activation is discussed in the context of endurance adaptation. " * 2,
        ],
        drugs=[],
    )


def test_every_planner_query_is_executed(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    queries = ["metformin gluconeogenesis", "metformin IGF-1", "hematocrit", "AMPK activation"]
    with open_retriever(config, embedder) as retriever:
        run = retriever.retrieve(queries)
    assert run.queries == queries
    assert set(run.per_query_counts) == set(queries)


def test_results_from_multiple_queries_are_unioned(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    with open_retriever(config, embedder) as retriever:
        glucose = {item.doc_id for item in retriever.retrieve(["hepatic gluconeogenesis"]).evidence}
        markers = {item.doc_id for item in retriever.retrieve(["hematocrit HDL markers"]).evidence}
        both = {
            item.doc_id
            for item in retriever.retrieve(["hepatic gluconeogenesis", "hematocrit HDL markers"]).evidence
        }
    assert glucose - both == set()
    assert markers - both == set()
    assert len(both) >= len(glucose)


def test_duplicate_queries_are_collapsed(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    with open_retriever(config, embedder) as retriever:
        run = retriever.retrieve(["metformin", "Metformin", "  metformin  "])
    assert len(run.queries) == 1


def test_evidence_is_deduplicated(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    with open_retriever(config, embedder) as retriever:
        run = retriever.retrieve(["metformin", "metformin glucose", "metformin liver"])
    doc_ids = [item.doc_id for item in run.evidence]
    assert len(doc_ids) == len(set(doc_ids)), "the same document must not appear twice"
    texts = [" ".join(item.text.lower().split()) for item in run.evidence]
    assert len(texts) == len(set(texts))


def test_dense_retrieval_works_without_the_lexical_index(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    with open_retriever(config, embedder, use_lexical=False) as retriever:
        run = retriever.retrieve(["gastrointestinal upset when starting"])
    assert run.evidence
    assert all(
        channel.endswith("dense") for item in run.evidence for channel in item.channels
    ), "no lexical index means only dense channels may fire"


def test_lexical_retrieval_works_without_dense_search(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    config.data["retrieval"]["dense_top_k"] = 0
    config.data["retrieval"]["fact_dense_top_k"] = 0
    with open_retriever(config, embedder) as retriever:
        run = retriever.retrieve(["AMPK"])
    assert run.evidence
    assert "AMPK" in run.evidence[0].text
    assert all(
        "dense" not in channel for item in run.evidence for channel in item.channels
    )


def test_hybrid_combines_both_channels(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    with open_retriever(config, embedder) as retriever:
        run = retriever.retrieve(["metformin IGF-1", "gastrointestinal upset"])
    fired = {channel for item in run.evidence for channel in item.channels}
    assert any("dense" in channel for channel in fired)
    assert any("lexical" in channel for channel in fired)


def test_entity_channel_fires_for_aliases(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    with open_retriever(config, embedder) as retriever:
        run = retriever.retrieve(["something unrelated to anything"], aliases=["metformin"])
    assert "entity" in run.channel_counts
    assert any("entity" in item.channels for item in run.evidence)


def test_a_passage_found_by_several_queries_outranks_a_single_hit(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    with open_retriever(config, embedder) as retriever:
        run = retriever.retrieve(
            ["metformin IGF-1", "IGF-1 signalling", "growth hormone IGF-1", "AMPK activation"]
        )
    top = run.evidence[0]
    assert len(top.matched_queries) > 1, "fusion must reward agreement across queries"


def test_evidence_carries_traceable_provenance(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    with open_retriever(config, embedder) as retriever:
        item = retriever.retrieve(["metformin IGF-1"]).evidence[0]
    provenance = item.provenance()
    assert provenance["source_id"]
    assert provenance["chunk_id"]
    assert provenance["timestamp_start"] is not None
    assert provenance["source_text"]
    assert provenance["source_sha256"]
    assert provenance["source_type"] == "transcript"
    assert provenance["locator"]


def test_evidence_used_by_an_earlier_section_is_demoted_not_excluded(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    with open_retriever(config, embedder) as retriever:
        baseline = retriever.retrieve(["metformin glucose liver"])
        top = baseline.evidence[0]
        demoted = retriever.retrieve(["metformin glucose liver"], demote=[top.doc_id])

    doc_ids = [item.doc_id for item in demoted.evidence]
    assert top.doc_id in doc_ids, "a demoted passage must stay available, not disappear"
    assert doc_ids[0] != top.doc_id or len(doc_ids) == 1
    score = next(item.score for item in demoted.evidence if item.doc_id == top.doc_id)
    assert score < top.score


def test_the_penalty_can_be_switched_off(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    config.data["retrieval"]["reused_evidence_penalty"] = 0
    with open_retriever(config, embedder) as retriever:
        baseline = retriever.retrieve(["metformin glucose liver"])
        top = baseline.evidence[0]
        again = retriever.retrieve(["metformin glucose liver"], demote=[top.doc_id])
    assert again.evidence[0].doc_id == top.doc_id


def test_merge_runs_accumulates_scores_and_queries():
    def make(doc_id, score, query):
        return Evidence(
            doc_id=doc_id,
            kind="chunk",
            text=f"text for {doc_id}",
            score=score,
            matched_queries=[query],
            channels=["chunk_dense"],
            payload={"source_id": "v", "text": f"text for {doc_id}"},
        )

    first = RetrievalRun(queries=["q1"], evidence=[make("a", 1.0, "q1"), make("b", 0.5, "q1")])
    second = RetrievalRun(queries=["q2"], evidence=[make("b", 0.9, "q2")])
    merged = merge_runs([first, second], limit=10)

    assert merged.queries == ["q1", "q2"]
    scores = {item.doc_id: item.score for item in merged.evidence}
    assert scores["b"] == 1.4
    by_id = {item.doc_id: item for item in merged.evidence}
    assert by_id["b"].matched_queries == ["q1", "q2"]
    assert [item.label for item in merged.evidence] == ["E1", "E2"]


# -- how the per-query rankings become one evidence set -----------------------
#
# These build the ranking structures directly rather than going through Qdrant,
# because the failure they pin needs about fifty queries and a document that
# ranks for all of them -- a shape the seeded test corpus is far too small to
# produce, and the exact shape a real section has.


def _item(doc_id, score, source="hub-source"):
    return Evidence(
        doc_id=doc_id,
        kind="chunk",
        text=f"text for {doc_id}",
        score=score,
        payload={"source_id": source, "text": f"text for {doc_id}"},
    )


def _crowded_section(query_count=20, hub_count=30):
    """One source answers every query passably; one document answers one query well.

    This is the corpus shape that broke the trenbolone report: a handful of long,
    thorough sources rank for every phrasing, so summing fusion scores across
    queries ranks by general aboutness and the specific answer never surfaces.
    """
    hubs = {f"hub{index}": 1.0 - index * 0.01 for index in range(hub_count)}
    query_hits = {
        f"q{number}": dict(hubs) for number in range(query_count - 1)
    }
    # The last query has one good answer that no other query ranks at all.
    query_hits[f"q{query_count - 1}"] = {"chunk:needle": 0.9, "chunk:hub0": 0.05}
    query_hits = {
        query: {f"chunk:{doc}" if not doc.startswith("chunk:") else doc: score
                for doc, score in hits.items()}
        for query, hits in query_hits.items()
    }

    pool = [
        _item(doc_id, sum(hits.get(f"chunk:{doc_id}", 0.0) for hits in query_hits.values()))
        for doc_id in hubs
    ]
    pool.append(_item("needle", 0.95, source="obscure-source"))
    return pool, query_hits


def test_summed_fusion_buries_the_answer_to_a_single_query():
    """The behaviour being fixed, pinned so the fix is measured against it."""
    pool, query_hits = _crowded_section()
    selected = select_evidence(pool, query_hits, final_k=10, mode="sum")
    assert [item.doc_id for item in selected] == sorted(
        (item.doc_id for item in pool), key=lambda doc: -next(i.score for i in pool if i.doc_id == doc)
    )[:10]
    assert "needle" not in {item.doc_id for item in selected}


def test_span_allocation_finds_the_answer_the_summed_score_buries():
    pool, query_hits = _crowded_section()
    selected = select_evidence(
        pool, query_hits, final_k=10, mode="span", span_reserve=0.6
    )
    assert "needle" in {item.doc_id for item in selected}
    assert len(selected) == 10, "the budget must still be filled"


def test_span_serves_the_queries_the_score_ordered_tier_will_not():
    """A query whose best answer already leads does not need a reserved slot."""
    pool, query_hits = _crowded_section()
    selected = select_evidence(pool, query_hits, final_k=10, mode="span", span_reserve=0.6)
    doc_ids = {item.doc_id for item in selected}
    # Tier 2 still carries the consensus material.
    assert "hub0" in doc_ids


def test_one_source_cannot_fill_a_section():
    """One long, thorough source took 24 of 45 slots in a real section."""
    from collections import Counter

    # Six sources, five passages each: the cap has somewhere else to go.
    pool = [
        _item(f"s{source}-d{index}", 1.0 - source * 0.1 - index * 0.001, source=f"source{source}")
        for source in range(6)
        for index in range(5)
    ]
    query_hits = {"q0": {f"chunk:{item.doc_id}": item.score for item in pool}}

    uncapped = select_evidence(pool, query_hits, final_k=12, mode="span")
    assert Counter(item.source_id for item in uncapped).most_common(1)[0][1] > 3

    capped = select_evidence(pool, query_hits, final_k=12, mode="span", max_items_per_source=3)
    counts = Counter(item.source_id for item in capped)
    assert max(counts.values()) == 3
    assert len(capped) == 12, "the budget is still filled"
    assert len(counts) >= 4, "the freed slots go to other sources"


def test_the_source_cap_relaxes_rather_than_starving_a_thin_compound():
    """Everything from one source, fewer items than the budget: keep them all."""
    pool = [_item(f"d{index}", 1.0 - index * 0.1) for index in range(6)]
    query_hits = {"q0": {f"chunk:d{index}": 1.0 - index * 0.1 for index in range(6)}}
    selected = select_evidence(
        pool, query_hits, final_k=45, mode="span", max_items_per_source=2
    )
    assert len(selected) == 6, "a diversity rule must never cost a thin compound evidence"


def test_sum_mode_reproduces_the_previous_ordering():
    pool = [_item("a", 3.0), _item("b", 2.0), _item("c", 1.0)]
    query_hits = {"q0": {"chunk:c": 5.0}}
    selected = select_evidence(pool, query_hits, final_k=3, mode="sum")
    assert [item.doc_id for item in selected] == ["a", "b", "c"]
    assert [item.label for item in selected] == ["E1", "E2", "E3"]


def test_an_unknown_fusion_mode_is_rejected():
    import pytest

    with pytest.raises(ValueError, match="fusion_mode"):
        select_evidence([_item("a", 1.0)], {}, final_k=1, mode="nonsense")


def test_a_coverage_pass_can_contribute_on_the_strength_of_its_own_query():
    """The defect this fixes: coverage rounds found 474 passages and landed 5.

    The follow-up pass has one query and no accumulated score, so under a merge
    that re-sorts on the summed total it can never outrank an initial pass that
    has fifty queries behind it.
    """
    initial_pool, initial_hits = _crowded_section(query_count=20, hub_count=30)
    initial = RetrievalRun(
        queries=[q for q in initial_hits if q != "q19"],
        evidence=initial_pool[:10],
        pool=initial_pool,
        query_hits={q: h for q, h in initial_hits.items() if q != "q19"},
    )
    gap_answer = _item("gap-answer", 0.4, source="page-nobody-else-ranks")
    follow_up = RetrievalRun(
        queries=["the gap the coverage checker named"],
        evidence=[gap_answer],
        pool=[gap_answer],
        query_hits={"the gap the coverage checker named": {"chunk:gap-answer": 0.4}},
    )

    buried = merge_runs([initial, follow_up], limit=10, mode="sum")
    assert "gap-answer" not in {item.doc_id for item in buried.evidence}

    merged = merge_runs([initial, follow_up], limit=10, mode="span", span_reserve=0.6)
    assert "gap-answer" in {item.doc_id for item in merged.evidence}


def test_merging_unions_the_candidate_pools_not_just_the_selected_sets():
    first = RetrievalRun(
        queries=["q1"],
        evidence=[_item("a", 1.0)],
        pool=[_item("a", 1.0), _item("deep", 0.01)],
        query_hits={"q1": {"chunk:a": 1.0, "chunk:deep": 0.01}},
    )
    merged = merge_runs([first], limit=10, mode="span")
    assert "deep" in {item.doc_id for item in merged.evidence}, (
        "a candidate below one pass's cut must stay reachable after the merge"
    )


# -- the batched dense backend ------------------------------------------------
def test_the_dense_backend_flag_is_not_inside_the_fingerprinted_block():
    """Where this setting lives is load-bearing, not a tidiness question.

    `corpus_fingerprint` covers the whole `retrieval` block (`bulk.py`), so a
    knob added there would stale all 192 reports on disk the moment it appeared
    -- and staleness is how a bulk run decides what to regenerate. It lives
    under `storage`, which the fingerprint does not cover, because switching how
    a vector is scored must not be able to invalidate a corpus.
    """
    from pathlib import Path

    from dmm.config import load_config

    config = load_config(Path("config/pipeline.yaml"))

    assert "dense_backend" not in (config.get("retrieval") or {})
    assert config.get("storage.dense_backend") in ("qdrant", "matrix")


def test_the_matrix_backend_returns_the_same_documents_as_the_store(
    chunk_store_with_vectors,
):
    """The retriever is the integration point, so it is where this is proved.

    The unit tests show `MatrixDenseIndex` agrees with the store. This shows the
    retriever wired to it returns the same documents it returned before, which
    is the claim a 115-hour regeneration would rest on.
    """
    store, _ = chunk_store_with_vectors
    from dmm.retrieval.matrix_index import index_from_store

    index = index_from_store(store)
    query = [0.5, 0.5, 0.7]

    assert {h.doc_id for h in store.search(query, 3)} == {
        h.doc_id for h in index.search(query, 3)
    }


def test_a_retriever_given_a_matrix_index_uses_it_instead_of_the_store(
    chunk_store_with_vectors,
):
    """The store must not be consulted for dense hits once a matrix is present.

    Otherwise the feature is a no-op that still pays the 454.5 ms it exists to
    avoid, and every measurement of it would be measuring the old path.
    """
    from dmm.retrieval.matrix_index import index_from_store

    store, _ = chunk_store_with_vectors
    index = index_from_store(store)

    calls = []
    original = store.search

    def counting_search(vector, top_k):
        calls.append(top_k)
        return original(vector, top_k)

    store.search = counting_search
    try:
        from dmm.retrieval.hybrid_retriever import HybridRetriever

        hits = HybridRetriever._dense_hits(store, index, [0.5, 0.5, 0.7], 3)
    finally:
        store.search = original

    assert calls == [], "the store was searched even though a matrix index was supplied"
    assert [h.doc_id for h in hits] == [
        h.doc_id for h in index.search([0.5, 0.5, 0.7], 3)
    ]


def test_without_a_matrix_index_the_store_is_still_used(chunk_store_with_vectors):
    """The default path is unchanged, which is what makes this safe to ship off."""
    from dmm.retrieval.hybrid_retriever import HybridRetriever

    store, _ = chunk_store_with_vectors
    hits = HybridRetriever._dense_hits(store, None, [1.0, 0.0, 0.0], 2)

    assert [h.doc_id for h in hits] == [h.doc_id for h in store.search([1.0, 0.0, 0.0], 2)]


def test_the_matrix_backend_retrieves_the_same_evidence_as_the_store(
    config, embedder, workspace
):
    """The claim a regeneration would rest on, at the integration level.

    Same corpus, same queries, same retriever -- only the backend differs. Run
    through the real ingest so the evidence pipeline is genuinely exercised: an
    earlier version of this test used a hand-built store whose payloads were too
    thin to produce any evidence at all, so it compared two empty lists and
    passed against a deliberately reversed index.

    The limit is below the number of chunks on purpose. Which documents come
    back has to be decided by ranking, or this asserts nothing about ranking.
    """
    seed(workspace)
    ingest(config, embedder)
    queries = ["metformin gluconeogenesis", "hematocrit", "AMPK activation"]

    config.data.setdefault("storage", {})["dense_backend"] = "qdrant"
    with open_retriever(config, embedder) as retriever:
        from_store = retriever.retrieve(queries, limit=3)

    config.data["storage"]["dense_backend"] = "matrix"
    with open_retriever(config, embedder) as retriever:
        assert retriever.chunk_matrix is not None, "the backend flag did nothing"
        from_matrix = retriever.retrieve(queries, limit=3)

    assert len(from_store.evidence) == 3, "the limit has to bind or this proves nothing"
    assert [item.doc_id for item in from_store.evidence] == [
        item.doc_id for item in from_matrix.evidence
    ]


def test_the_matrix_backend_is_off_unless_it_is_asked_for(config, embedder, workspace):
    """Default behaviour is untouched, which is what makes this safe to land
    while a 115-hour regeneration is running on the old path."""
    seed(workspace)
    ingest(config, embedder)

    config.data.setdefault("storage", {})["dense_backend"] = "qdrant"
    with open_retriever(config, embedder) as retriever:
        assert retriever.chunk_matrix is None

    config.data["storage"]["dense_backend"] = "matrix"
    with open_retriever(config, embedder) as retriever:
        assert retriever.chunk_matrix is not None


# -- deterministic channel order ---------------------------------------------
def test_channel_hits_are_ordered_before_fusion_so_a_tie_cannot_drift():
    """The defect the batched backend exposed, fixed where it lives.

    RRF weights by rank -- `weight / (fusion_k + rank + 1)` -- so two documents
    with an identical score contribute *different* fused scores depending only on
    which one a scan happened to return first. Nothing in the pipeline specified
    that order, so a tie did not stay contained: measured across three compounds,
    swapping a tied pair moved the fused score of 3.9% of unrelated documents and
    changed membership in 6 of 48 retrieval windows, in one case dropping a
    document scoring 0.567 for one scoring 0.152.

    Ordering every channel's hits by `(-score, doc_id)` before they reach fusion
    makes the arbitrary choice a specified one. It is not about the new backend:
    it makes the *shipped* path reproducible, which it was not.
    """
    from dmm.retrieval.hybrid_retriever import order_hits
    from dmm.retrieval.store import StoredHit

    tied = [
        StoredHit(doc_id="zulu", score=0.5, payload={}, rank=0),
        StoredHit(doc_id="alpha", score=0.5, payload={}, rank=1),
        StoredHit(doc_id="mike", score=0.5, payload={}, rank=2),
    ]

    assert [h.doc_id for h in order_hits(tied)] == ["alpha", "mike", "zulu"]


def test_ordering_hits_reassigns_rank_so_fusion_sees_the_new_order():
    """RRF reads `rank`, so re-sorting without renumbering would change nothing."""
    from dmm.retrieval.hybrid_retriever import order_hits
    from dmm.retrieval.store import StoredHit

    ordered = order_hits([
        StoredHit(doc_id="zulu", score=0.5, payload={}, rank=0),
        StoredHit(doc_id="alpha", score=0.5, payload={}, rank=1),
    ])

    assert [h.rank for h in ordered] == [0, 1]
    assert ordered[0].doc_id == "alpha"


def test_a_higher_score_still_outranks_a_lower_one():
    """The tie-break must never reorder documents that are not tied."""
    from dmm.retrieval.hybrid_retriever import order_hits
    from dmm.retrieval.store import StoredHit

    ordered = order_hits([
        StoredHit(doc_id="zebra", score=0.9, payload={}, rank=0),
        StoredHit(doc_id="apple", score=0.1, payload={}, rank=1),
    ])

    assert [h.doc_id for h in ordered] == ["zebra", "apple"]


def test_ordering_is_stable_across_input_order():
    """Two scans returning the same tied set in different orders must agree."""
    from dmm.retrieval.hybrid_retriever import order_hits
    from dmm.retrieval.store import StoredHit

    def hits(ids):
        return [StoredHit(doc_id=i, score=0.5, payload={}, rank=n) for n, i in enumerate(ids)]

    assert [h.doc_id for h in order_hits(hits(["c", "a", "b"]))] == [
        h.doc_id for h in order_hits(hits(["b", "c", "a"]))
    ]


def test_scores_within_float_noise_are_treated_as_tied():
    """Exact equality is not enough, because the two backends disagree slightly.

    A batched matmul accumulates a 768-term dot product in a different order
    than a per-query scan, so the same pair of documents can come back with
    scores differing by about 2e-7 -- roughly two float32 ulp. Sorting on exact
    equality leaves those free to swap, which then moves fused scores by rank
    exactly as a true tie did.

    Measured: pinning exact ties alone took the share of documents whose fused
    score moved between backends from 3.90% to 1.45%. The remainder is this.

    1e-6 is chosen to sit an order of magnitude above float32 epsilon (1.19e-7)
    and far below any difference that carries meaning in a cosine over embedded
    text.
    """
    from dmm.retrieval.hybrid_retriever import order_hits
    from dmm.retrieval.store import StoredHit

    # `zulu` scores fractionally HIGHER, so score order and id order disagree.
    # Without quantisation `zulu` wins on score; with it the pair is tied and
    # `alpha` wins on id. An earlier version of this test had the higher score
    # on `alpha`, so it passed against unquantised code for the wrong reason.
    ordered = order_hits([
        StoredHit(doc_id="zulu", score=0.5000002, payload={}, rank=0),
        StoredHit(doc_id="alpha", score=0.5000000, payload={}, rank=1),
    ])

    assert [h.doc_id for h in ordered] == ["alpha", "zulu"], (
        "scores 2e-7 apart are noise, and must order by id rather than by which "
        "backend rounded which way"
    )


def test_a_difference_above_the_noise_floor_still_ranks_by_score():
    """The quantisation must not flatten differences that actually mean something."""
    from dmm.retrieval.hybrid_retriever import order_hits
    from dmm.retrieval.store import StoredHit

    ordered = order_hits([
        StoredHit(doc_id="zulu", score=0.5001, payload={}, rank=0),
        StoredHit(doc_id="alpha", score=0.5000, payload={}, rank=1),
    ])

    assert [h.doc_id for h in ordered] == ["zulu", "alpha"]


def test_the_dense_channel_over_fetches_so_a_tie_at_the_cut_cannot_decide_membership():
    """The residual that ordering alone could not reach.

    Truncation happens inside the backend: ask for `top_k` and the store returns
    its own `top_k`, so when documents tie *at the k-th position* the two
    backends hand back genuinely different SETS, not different orders.
    `order_hits` can only sort what it is given.

    Measured on the live corpus at top_k=10: 2 of 60 queries returned a
    different set. Fetching past the cut and truncating after the deterministic
    sort took that to 0 of 60, and again at a larger margin.
    """
    from dmm.retrieval.hybrid_retriever import HybridRetriever
    from dmm.retrieval.store import StoredHit

    asked = []

    class CountingStore:
        def search(self, vector, top_k):
            asked.append(top_k)
            return [StoredHit(doc_id=f"d{n}", score=1.0 - n / 100, payload={}, rank=n)
                    for n in range(top_k)]

    hits = HybridRetriever._dense_hits(CountingStore(), None, [1.0, 0.0], 5)

    assert asked and asked[0] > 5, "the channel must look past the cut, not at it"
    assert len(hits) == 5, "and still return exactly what was asked for"


def test_a_tie_spanning_the_cut_resolves_the_same_way_whatever_order_it_arrives_in():
    """Two backends returning one tied set in different orders must agree."""
    from dmm.retrieval.hybrid_retriever import HybridRetriever
    from dmm.retrieval.store import StoredHit

    def store_returning(ids):
        class S:
            def search(self, vector, top_k):
                return [StoredHit(doc_id=i, score=0.5, payload={}, rank=n)
                        for n, i in enumerate(ids[:top_k])]
        return S()

    forward = HybridRetriever._dense_hits(store_returning(["a", "b", "c", "d"]), None, [1.0], 2)
    reverse = HybridRetriever._dense_hits(store_returning(["d", "c", "b", "a"]), None, [1.0], 2)

    assert [h.doc_id for h in forward] == [h.doc_id for h in reverse] == ["a", "b"]


def test_ranks_are_renumbered_after_the_cut():
    """Fusion reads rank, so the surviving items must be numbered 0..k-1."""
    from dmm.retrieval.hybrid_retriever import HybridRetriever
    from dmm.retrieval.store import StoredHit

    class S:
        def search(self, vector, top_k):
            return [StoredHit(doc_id=f"d{n}", score=1.0 - n / 100, payload={}, rank=n)
                    for n in range(top_k)]

    assert [h.rank for h in HybridRetriever._dense_hits(S(), None, [1.0], 3)] == [0, 1, 2]

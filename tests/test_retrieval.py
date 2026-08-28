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

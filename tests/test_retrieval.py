"""Hybrid retrieval: multiple queries, union, deduplication, channel independence."""

from __future__ import annotations

from dmm.retrieval.hybrid_retriever import Evidence, RetrievalRun, merge_runs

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

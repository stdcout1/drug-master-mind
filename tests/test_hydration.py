"""Post-selection hydration.

Chunks are indexed small because small chunks rank well. That is a retrieval
property, and it stops being useful the moment a chunk has been selected: the
sentence that won the ranking is often one sentence away from the figure the
section actually needed.

The corpus already stores the fix. Every chunk carries up to
`chunking.context_chars` of the source text on each side of it, written at
ingestion and carried through retrieval, merging and reranking. Until now it
reached the debug artifacts and no model. These tests pin that it now reaches
the organizer and the writer, that it stays visibly separate from the retrieved
passage, that it is budgeted, and that nothing about the chunk's identity moves
when it does.
"""

from __future__ import annotations

from dmm.generation.prompts import ASSIGNED, RESERVE, format_evidence, hydration_summary
from dmm.retrieval.hybrid_retriever import Evidence

from tests.conftest import ingest, open_retriever, write_transcript
from tests.test_claims import NEARBY, RETRIEVED, build, chunk, label_carrying, writer_prompt
from tests.test_claims import organizer_promoting, seed


def fact(label: str, text: str, **payload) -> Evidence:
    item = Evidence(doc_id=f"fact-{label}", kind="fact", text=text, payload=payload)
    item.label = label
    return item


def test_the_retrieved_passage_is_labelled_separately_from_its_context():
    """A model must not be able to mistake the neighbourhood for the passage."""
    block = format_evidence(
        [chunk("E1", "the retrieved sentence", before="what came before", after="what came after")],
        excerpt_chars=900,
        context_chars=200,
    )
    assert "NEARBY CONTEXT BEFORE: what came before" in block
    assert "RETRIEVED PASSAGE: the retrieved sentence" in block
    assert "NEARBY CONTEXT AFTER: what came after" in block


def test_hydration_is_off_when_no_context_is_budgeted():
    """The previous rendering, unchanged, so the two can be compared."""
    item = chunk("E1", "the retrieved sentence", before="what came before")
    assert format_evidence([item], excerpt_chars=900) == "[E1] the retrieved sentence"
    assert format_evidence([item], excerpt_chars=900, context_chars=0) == (
        "[E1] the retrieved sentence"
    )


def test_a_chunk_with_no_stored_context_renders_as_one_line():
    block = format_evidence([chunk("E1", "a passage")], excerpt_chars=900, context_chars=200)
    assert block == "[E1] a passage"


def test_a_fact_is_not_hydrated():
    """A fact is already one statement, and the context on it is its parent chunk's.

    Surrounding a claim-level item with the paragraph it was extracted from
    reintroduces exactly the ambiguity extracting it removed.
    """
    block = format_evidence(
        [fact("E1", "The compound lowers HDL.", category="adverse_effect", context="a long chunk")],
        excerpt_chars=900,
        context_chars=200,
    )
    assert block == "[E1] (adverse_effect) The compound lowers HDL."
    assert "NEARBY CONTEXT" not in block


def test_a_facts_qualifier_survives_hydrated_rendering():
    block = format_evidence(
        [fact("E1", "The compound lowers HDL.", qualifier="at high doses")],
        excerpt_chars=900,
        context_chars=200,
    )
    assert "stated with the qualification: at high doses" in block


def test_the_context_budget_is_spent_in_order():
    """A wide section gives up context at the tail, not at the front.

    Assigned material is rendered first, so a budget that runs out costs the
    low-priority end of the block rather than the passages the plan was built
    from -- and never costs a retrieved passage itself.
    """
    items = [
        chunk(f"E{index}", f"passage {index}", before="B" * 400, after="A" * 400)
        for index in range(1, 5)
    ]
    block = format_evidence(items, excerpt_chars=900, context_chars=200, context_budget=500)
    assert "NEARBY CONTEXT BEFORE" in block.split("[E2]")[0]
    assert block.count("NEARBY CONTEXT BEFORE") < 4, "the budget must actually bind"
    for index in range(1, 5):
        assert f"passage {index}" in block, "the budget never costs a retrieved passage"


def test_dispositions_are_rendered_as_labels():
    block = format_evidence(
        [chunk("E1", "first"), chunk("E2", "second")],
        excerpt_chars=900,
        dispositions={"E1": ASSIGNED, "E2": RESERVE},
    )
    assert "[E1] ASSIGNED" in block
    assert "[E2] SUPPORTING" in block
    assert "ASSIGNED is the material the structure above was built from" in block


def test_the_hydration_summary_keeps_identity_without_copying_the_text():
    item = chunk(
        "E13",
        RETRIEVED,
        before=NEARBY,
        chunk_id="abc123",
        source_id="X7dKWMy3QEo",
        locator="Parabolan Deep-Dive @ 01:12:39-01:14:05",
    )
    summary = hydration_summary([item], {"E13": ASSIGNED})[0]
    assert summary["evidence_id"] == "E13"
    assert summary["chunk_id"] == "abc123"
    assert summary["source_id"] == "X7dKWMy3QEo"
    assert summary["locator"].startswith("Parabolan Deep-Dive")
    assert summary["disposition"] == ASSIGNED
    assert summary["context_before_chars"] == len(NEARBY)
    assert RETRIEVED not in str(summary), "the passage is already in final_evidence.json"


# -- through the pipeline ----------------------------------------------------
def test_the_writer_sees_neighbouring_context_the_retrieved_passage_lacks(
    config, embedder, workspace
):
    """The E13 case.

    The retrieved sentence carries one ester's half-life. The two others are in
    the source text stored beside it, in a subsection about half-lives across
    esters, and before this they were rendered to nobody.
    """
    seed(workspace)
    ingest(config, embedder)
    _, llm = build(
        config,
        embedder,
        organizer_promoting(
            "The compound has a reported active life of 2-3 days.", "Active life: 2-3 days"
        ),
    )

    prompt = writer_prompt(llm)
    assert "NEARBY CONTEXT" in prompt
    assert "4.5 to 10.5 days" in prompt, (
        "a figure one sentence outside the retrieved passage must still reach the writer"
    )


def test_the_organizer_sees_it_too(config, embedder, workspace):
    """It can only promote a span it was shown."""
    seed(workspace)
    ingest(config, embedder)
    _, llm = build(
        config,
        embedder,
        organizer_promoting(
            "The compound has a reported active life of 2-3 days.", "Active life: 2-3 days"
        ),
    )
    organizer = next(prompt for prompt in llm.structured_prompts if "subsections" in prompt)
    assert "NEARBY CONTEXT" in organizer
    assert "4.5 to 10.5 days" in organizer


def test_hydration_adds_context_without_changing_chunk_identity(config, embedder, workspace):
    """Hydration is a rendering decision. Nothing about provenance moves.

    Same chunk ID, same source, same locator, same timestamps -- and the same
    IDs a corpus of 14,804 chunks was indexed under, because none of this
    touches ingestion.
    """
    seed(workspace)
    ingest(config, embedder)

    with open_retriever(config, embedder) as retriever:
        run = retriever.retrieve(["ester half life"], aliases=["metformin"])
    before = {
        item.label: (item.doc_id, item.payload.get("chunk_id"), item.source_id,
                     item.payload.get("locator"))
        for item in run.evidence
    }
    assert before, "the test needs something retrieved"

    hydrated = format_evidence(run.evidence, excerpt_chars=900, context_chars=200)
    assert "NEARBY CONTEXT" in hydrated
    after = {
        item.label: (item.doc_id, item.payload.get("chunk_id"), item.source_id,
                     item.payload.get("locator"))
        for item in run.evidence
    }
    assert before == after
    for item in run.evidence:
        record = item.provenance()
        assert record["doc_id"] == record["chunk_id"]
        assert record["source_sha256"]


def test_the_writer_evidence_artifact_shows_what_arrived(config, embedder, workspace):
    import json

    seed(workspace)
    ingest(config, embedder)
    result, _ = build(
        config,
        embedder,
        organizer_promoting(
            "The compound has a reported active life of 2-3 days.", "Active life: 2-3 days"
        ),
    )

    directory = config.resolve("debug.dir") / "metformin" / "overview"
    summary = json.loads((directory / "writer_evidence.json").read_text(encoding="utf-8"))
    assert summary["evidence_ids"] == result.written.evidence_ids
    assert {item["disposition"] for item in summary["items"]} <= {
        "assigned",
        "reserve",
        "belongs_elsewhere",
        "irrelevant",
    }
    assert any(item["context_before_chars"] or item["context_after_chars"] for item in summary["items"])

    rendered = (directory / "writer_evidence.txt").read_text(encoding="utf-8")
    assert "NEARBY CONTEXT" in rendered
    assert rendered == result.written.evidence_block

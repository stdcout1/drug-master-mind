"""Section pipeline: coverage loops, stage isolation, and PED.md's role."""

from __future__ import annotations

import hashlib
import json

from dmm.debug import DebugWriter
from dmm.generation.report_builder import ReportBuilder
from dmm.retrieval.store import chunk_store, open_client

from tests.conftest import ScriptedLLM, ingest, open_retriever, write_transcript

PED_PHRASE = "Readers pursuing growth hormone protocols generally want high IGF-1 signalling"


def seed(workspace):
    write_transcript(
        workspace / "transcripts",
        "va",
        "Metformin overview",
        [
            "Metformin is a biguanide originally used for type two diabetes management. " * 2,
            "It reduces hepatic glucose output rather than pushing insulin higher. " * 2,
        ],
        drugs=["metformin"],
    )
    write_transcript(
        workspace / "transcripts",
        "vb",
        "Assorted questions",
        [
            "Someone asked about training splits and how much volume is useful. " * 2,
            "He noted that metformin may reduce IGF-1 signalling in some people. " * 2,
            "Then a question about creatine timing came up instead. " * 2,
        ],
        drugs=["metformin"],
    )


def build_llm(*, coverage_queries=None, subsections=None, writer=None):
    routes = [
        (
            "general_queries",
            {"general_queries": ["metformin mechanism", "hepatic glucose"], "ped_context_queries": ["metformin IGF-1"]},
        ),
        (
            "additional_queries",
            {"gaps": ["nothing on IGF-1"], "additional_queries": list(coverage_queries or [])},
        ),
    ]
    if subsections is not None:
        routes.append(("subsections", subsections))
    return ScriptedLLM(
        routes,
        text_response=writer or "### Findings\n\nThe compound reduces hepatic glucose output.",
    )


def make_builder(config, embedder, retriever, llm):
    return ReportBuilder(
        config,
        retriever=retriever,
        llm=llm,
        embedder=embedder,
        debug=DebugWriter(config.resolve("debug.dir"), enabled=True),
        log=lambda message: None,
    )


def test_near_duplicate_titles_counts_rewordings_the_exact_check_cannot_see():
    """The counter exists because the exact one understates the defect.

    Measured over the 32 reports on disk: 51 exactly-repeated titles, and 85
    near-duplicate pairs the exact count does not see. The organizer prompt was
    changed to name near-duplicates explicitly, so the number that says whether
    that worked has to be the loose one.
    """
    from dmm.generation.report_builder import near_duplicate_titles

    # An exact repeat belongs to `repeated_subsection_titles`, not here.
    assert near_duplicate_titles(["Cardiac risk", "Cardiac risk"]) == 0
    # A punctuation-only variant is caught here, and this is the gap worth having.
    # `repeated_subsection_titles` keys on `strip().lower()`, so "Cardiac Risk"
    # and "cardiac risk!" are two different headings to it and it reports
    # nothing. They are plainly the same heading, and something has to say so.
    assert near_duplicate_titles(["Cardiac Risk", "cardiac risk!"]) == 1
    # A real rewording is, when it shares enough of the heading.
    assert near_duplicate_titles(
        ["Cardiac remodeling and hypertrophy", "Cardiac remodeling and hypertrophy risk"]
    ) == 1
    # And the limit of a token measure, recorded rather than papered over: this
    # is not stemmed, so "interactions" and "interaction" are two words and the
    # pair scores 0.4. A stemmer would catch it and would also start pairing
    # headings that merely share a topic. The threshold is where the measurement
    # was taken, not where the method stops having edges.
    assert near_duplicate_titles(
        ["Glucocorticoid pathway interactions", "Glucocorticoid pathway interaction effects"]
    ) == 0
    # Unrelated headings are left alone.
    assert near_duplicate_titles(["Hepatic strain", "Injection site pain"]) == 0
    # Counted over distinct headings, so a title repeated three times that also
    # near-matches a fourth is one pair here rather than three.
    assert near_duplicate_titles(
        ["Liver enzyme elevation"] * 3 + ["Liver enzyme elevation risk"]
    ) == 1
    # The threshold is a knob, and lowering it pairs more. The glucocorticoid
    # pair above scores 0.4, so it is invisible at the shipped 0.6 and caught at
    # 0.4 -- which is the trade `generation.subsection_titles.near_duplicate_jaccard`
    # exists to let somebody make on measurement rather than by editing code.
    assert near_duplicate_titles(
        ["Glucocorticoid pathway interactions", "Glucocorticoid pathway interaction effects"],
        threshold=0.4,
    ) == 1


def test_coverage_queries_trigger_another_retrieval_pass(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    llm = build_llm(coverage_queries=["creatine timing"])
    section = config.sections()[0]

    with open_retriever(config, embedder) as retriever:
        builder = make_builder(config, embedder, retriever, llm)
        result = builder.build_section(
            drug="metformin",
            aliases=["metformin"],
            section=section,
            other_sections=[],
            already_covered=[],
            drug_context="",
        )

    executed = result.dossier_entry()["queries_executed"]
    assert "creatine timing" in executed, "a coverage-generated query must actually be run"
    extra = config.resolve("debug.dir") / "metformin" / "overview" / "additional_results_1.json"
    assert extra.is_file()
    assert json.loads(extra.read_text(encoding="utf-8"))["queries"] == ["creatine timing"]


def test_coverage_stops_when_nothing_more_is_proposed(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    config.data["retrieval"]["max_coverage_iterations"] = 3
    llm = build_llm(coverage_queries=[])

    with open_retriever(config, embedder) as retriever:
        builder = make_builder(config, embedder, retriever, llm)
        result = builder.build_section(
            drug="metformin",
            aliases=["metformin"],
            section=config.sections()[0],
            other_sections=[],
            already_covered=[],
            drug_context="",
        )
    assert len(result.coverage) == 1, "an empty coverage result must end the loop immediately"


def test_maximum_coverage_iterations_is_respected(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    config.data["retrieval"]["max_coverage_iterations"] = 2

    counter = {"calls": 0}

    def endless(prompt):
        counter["calls"] += 1
        return {"gaps": ["more"], "additional_queries": [f"query variant {counter['calls']}"]}

    llm = ScriptedLLM(
        [
            ("general_queries", {"general_queries": ["metformin"], "ped_context_queries": []}),
            ("additional_queries", endless),
        ]
    )

    with open_retriever(config, embedder) as retriever:
        builder = make_builder(config, embedder, retriever, llm)
        result = builder.build_section(
            drug="metformin",
            aliases=["metformin"],
            section=config.sections()[0],
            other_sections=[],
            already_covered=[],
            drug_context="",
        )

    assert counter["calls"] == 2, "a coverage checker that never runs dry must still be capped"
    assert len(result.coverage) == 2


def _keep_only_the_first(prompt):
    """An organizer that assigns one item and explicitly rejects the rest."""
    labels = sorted(
        {token.strip("[]") for token in prompt.split() if token.startswith("[E")},
        key=lambda label: int(label[1:]),
    )
    return {
        "subsections": [{"title": "Only This", "focus": "one thing", "evidence_ids": [labels[0]]}],
        "excluded_evidence_ids": labels[1:],
        "belongs_elsewhere": [],
        "tensions": [],
        "coverage_note": "",
    }


def _build_with_organizer(config, embedder, organize):
    llm = build_llm(coverage_queries=[], subsections=organize)
    with open_retriever(config, embedder) as retriever:
        builder = make_builder(config, embedder, retriever, llm)
        result = builder.build_section(
            drug="metformin",
            aliases=["metformin"],
            section=config.sections()[0],
            other_sections=["How It Works"],
            already_covered=[],
            drug_context="",
        )
    return result, llm


def test_the_organizers_assignment_leads_the_writers_evidence(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    result, llm = _build_with_organizer(config, embedder, _keep_only_the_first)

    assert len(result.evidence) > 1, "the test is meaningless unless retrieval found several items"
    assert result.written.evidence_ids[0] == "E1", "the assigned item comes first"
    assert "[E1]" in llm.text_prompts[-1]


def test_evidence_the_organizer_rejected_is_backfilled_rather_than_deleted(
    config, embedder, workspace
):
    """The organizer decides structure, not what the section may know.

    Left as a gatekeeper it starves the writer: on the real corpus one section
    excluded 35 of its 45 items, among them the chunk carrying the compound's
    active life, and then recorded in its own coverage note that no such figure
    was in the evidence.
    """
    seed(workspace)
    ingest(config, embedder)
    result, llm = _build_with_organizer(config, embedder, _keep_only_the_first)

    limit = int(config.get("generation.writer_evidence_limit"))
    assert len(result.written.evidence_ids) == min(limit, len(result.evidence)), (
        "backfill must top the writer up to the limit, not hand it one item"
    )
    assert "[E2]" in llm.text_prompts[-1]
    # Backfill may only return items retrieval actually found.
    labels = {item.label for item in result.evidence}
    assert set(result.written.evidence_ids) <= labels
    assert len(set(result.written.evidence_ids)) == len(result.written.evidence_ids)


def test_backfill_can_be_switched_off(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    config.data["generation"]["writer_backfill"] = False
    result, llm = _build_with_organizer(config, embedder, _keep_only_the_first)

    assert len(result.evidence) > 1
    assert result.written.evidence_ids == ["E1"]
    assert "[E2]" not in llm.text_prompts[-1]
    dropped = result.evidence[1].text[:40]
    assert dropped not in llm.text_prompts[-1]


def test_writer_never_sees_the_retrieval_plan_or_coverage_output(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    llm = build_llm(coverage_queries=["some follow up query"])

    with open_retriever(config, embedder) as retriever:
        builder = make_builder(config, embedder, retriever, llm)
        builder.build_section(
            drug="metformin",
            aliases=["metformin"],
            section=config.sections()[0],
            other_sections=[],
            already_covered=[],
            drug_context="",
        )

    writer_prompt = llm.text_prompts[-1]
    assert "some follow up query" not in writer_prompt
    assert "general_queries" not in writer_prompt


def test_ped_context_reaches_the_writer_but_is_never_indexed(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)

    client = open_client(config)
    try:
        store = chunk_store(client, config)
        indexed = " ".join(
            payload.get("text", "") for payload in store.fetch(list(store.known_ids())).values()
        )
    finally:
        client.close()
    assert PED_PHRASE not in indexed, "PED.md must never enter the evidence corpus"

    llm = build_llm(coverage_queries=[])
    with open_retriever(config, embedder) as retriever:
        builder = make_builder(config, embedder, retriever, llm)
        result = builder.build_section(
            drug="metformin",
            aliases=["metformin"],
            section=config.sections()[0],
            other_sections=[],
            already_covered=[],
            drug_context="",
        )

    writer_prompt = llm.text_prompts[-1]
    assert PED_PHRASE in writer_prompt, "PED.md must reach the writer as audience context"
    assert "audience context, not evidence" in writer_prompt
    assert PED_PHRASE not in " ".join(item.text for item in result.evidence)


def test_ped_context_reaches_the_planner_as_context(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    llm = build_llm(coverage_queries=[])

    with open_retriever(config, embedder) as retriever:
        builder = make_builder(config, embedder, retriever, llm)
        builder.build_section(
            drug="metformin",
            aliases=["metformin"],
            section=config.sections()[0],
            other_sections=[],
            already_covered=[],
            drug_context="",
        )

    planner_prompt = llm.structured_prompts[0]
    assert PED_PHRASE in planner_prompt
    assert "NOT evidence that this substance affects any of it" in planner_prompt


def test_the_organizer_is_told_what_earlier_sections_already_covered(config, embedder, workspace):
    """Otherwise every section rebuilds the same subsection from the same
    high-scoring evidence, which is the cross-section repetition problem."""
    seed(workspace)
    ingest(config, embedder)
    llm = build_llm(coverage_queries=[])

    with open_retriever(config, embedder) as retriever:
        builder = make_builder(config, embedder, retriever, llm)
        builder.build_section(
            drug="metformin",
            aliases=["metformin"],
            section=config.sections()[1],
            other_sections=["Overview"],
            already_covered=["Overview: Hepatic Glucose Output; Origins"],
            drug_context="",
        )

    organizer_prompt = next(
        prompt for prompt in llm.structured_prompts if "subsections" in prompt
    )
    assert "Hepatic Glucose Output" in organizer_prompt
    assert "do not reuse any of these titles" in organizer_prompt.lower()
    # Being told is not enough on its own -- 17 of the 27 reports on disk reuse
    # a subsection title despite this block -- but a near-duplicate is the form
    # the repetition actually takes, so the instruction has to name it.
    assert "near-duplicate" in organizer_prompt.lower()


def test_report_generation_does_not_re_embed_the_corpus(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    document_calls_after_ingest = len(embedder.document_calls)
    assert document_calls_after_ingest > 0

    llm = build_llm(coverage_queries=[])
    with open_retriever(config, embedder) as retriever:
        builder = make_builder(config, embedder, retriever, llm)
        builder.build("metformin", ["dimethylbiguanide"])
        builder.build("metformin", ["dimethylbiguanide"])

    assert len(embedder.document_calls) == document_calls_after_ingest, (
        "generating reports must only embed queries, never the corpus"
    )


def test_full_report_is_assembled_section_by_section(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    llm = build_llm(coverage_queries=[])

    with open_retriever(config, embedder) as retriever:
        builder = make_builder(config, embedder, retriever, llm)
        report = builder.build("metformin", ["dimethylbiguanide"])
        paths = builder.write_outputs(report)

    assert "## Overview" in report.markdown
    assert "## How It Works" in report.markdown
    assert report.markdown.startswith("---\n")
    assert paths["report"].is_file()

    dossier = json.loads(paths["dossier"].read_text(encoding="utf-8"))
    assert dossier["draft_sha256"] == report.sha256
    assert hashlib.sha256(paths["report"].read_bytes()).hexdigest() == report.sha256
    assert len(dossier["sections"]) == 2
    assert dossier["sections"][0]["evidence"][0]["source_id"]
    assert dossier["sections"][0]["planner"]["executed_queries"]


def test_report_stats_count_this_report_and_not_the_process(config, embedder, workspace):
    """Two reports through one client, which is what a bulk run is.

    `stats["llm_calls"]` was the client's running total, so the dossiers on disk
    read 45, 66, 296 and 1152 calls for the same nine sections and none of them
    could be compared with any other. The second report here must cost what the
    first one did.
    """
    seed(workspace)
    ingest(config, embedder)
    llm = build_llm(coverage_queries=[])

    with open_retriever(config, embedder) as retriever:
        builder = make_builder(config, embedder, retriever, llm)
        first = builder.build("metformin", ["dimethylbiguanide"]).stats
        second = builder.build("metformin", ["dimethylbiguanide"]).stats

    assert first["llm_calls"] > 0
    assert second["llm_calls"] == first["llm_calls"]
    assert second["embedding_api_calls"] == first["embedding_api_calls"]
    # `llm_calls` counts calls and `llm_attempts` counts transport attempts. A
    # masteron dossier read 74 against 72 by role, and nothing said which
    # number answered which question.
    for stats in (first, second):
        assert stats["llm_attempts"] == stats["llm_calls"] + stats["llm_retries"]


def test_report_stats_report_transcription_and_repeated_titles(config, embedder, workspace):
    """Quality telemetry a healthy run still has to fill in.

    Both numbers were absent, and both failures are invisible without them: a
    section that transcribes its evidence keeps a normal word count, and a
    subsection title written twice reads fine in isolation.
    """
    seed(workspace)
    ingest(config, embedder)
    llm = build_llm(coverage_queries=[])

    with open_retriever(config, embedder) as retriever:
        builder = make_builder(config, embedder, retriever, llm)
        report = builder.build("metformin", ["dimethylbiguanide"])

    for key in (
        "transcribed_sections",
        "repeated_subsection_titles",
        "near_duplicate_subsection_titles",
        "max_verbatim_ratio",
    ):
        assert key in report.stats, f"{key} must be recorded even when it is zero"
    assert isinstance(report.stats["max_verbatim_ratio"], float)
    assert report.stats["transcribed_sections"] == 0
    # The scripted writer returns one heading for every section, so both
    # sections of this fixture are titled the same. That is exactly the shape
    # of the failure -- 17 of the 27 reports on disk reuse a title, one of them
    # six times -- and the counter has to see it.
    assert report.stats["repeated_subsection_titles"] == 1
    # An exact repeat is the other counter's to report, so this one does not
    # also count it. The two numbers describe disjoint pairs by construction.
    assert report.stats["near_duplicate_subsection_titles"] == 0


def test_debug_artifacts_record_every_stage(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    llm = build_llm(coverage_queries=["one more query"])

    with open_retriever(config, embedder) as retriever:
        builder = make_builder(config, embedder, retriever, llm)
        builder.build_section(
            drug="metformin",
            aliases=["metformin"],
            section=config.sections()[0],
            other_sections=[],
            already_covered=[],
            drug_context="",
        )

    directory = config.resolve("debug.dir") / "metformin" / "overview"
    for name in (
        "retrieval_plan.json",
        "retrieval_results.json",
        "coverage_pass_1.json",
        "additional_results_1.json",
        "final_evidence.json",
        "outline.json",
        "section.md",
    ):
        assert (directory / name).is_file(), f"missing debug artifact {name}"


def test_debug_output_can_be_disabled(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    llm = build_llm(coverage_queries=[])

    with open_retriever(config, embedder) as retriever:
        builder = ReportBuilder(
            config,
            retriever=retriever,
            llm=llm,
            embedder=embedder,
            debug=DebugWriter(config.resolve("debug.dir"), enabled=False),
            log=lambda message: None,
        )
        builder.build_section(
            drug="metformin",
            aliases=["metformin"],
            section=config.sections()[0],
            other_sections=[],
            already_covered=[],
            drug_context="",
        )
    assert not config.resolve("debug.dir").exists()

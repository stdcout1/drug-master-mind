"""The writer reporting from its evidence rather than reproducing it.

The failure this file exists for was found by reading a finished report. A
masteron `interactions` section had a healthy word count, nine `###` headings
and no error anywhere in the dossier, and its prose was the corpus's own
speech: filler words, a mis-transcribed compound name, and four paragraphs that
stopped mid-word on the clip marker and ran straight into the next heading.

Nothing in the pipeline looked at the finished prose and asked whether it was
written. Grounding checks that a claim is supported by its evidence, which a
transcription passes perfectly -- it is the evidence. The measurement here is
the other question: how much of this is the writer's own sentences.
"""

from __future__ import annotations

from typing import Any

from dmm.config import SectionSpec
from dmm.generation.organizer import Outline, Subsection
from dmm.generation.section_writer import (
    CLIP_MARKER,
    SectionWriter,
    transcription_ratio,
)
from dmm.retrieval.hybrid_retriever import Evidence

SECTION = SectionSpec(id="interactions", heading="Interactions", objective="What it stacks with.")

# Twenty-four words, so it carries thirteen twelve-word runs on its own.
SOURCE = (
    "usually low-density lipoprotein levels go up after increasing your anabolic androgenic "
    "steroid intake so you still need ancillaries and over-the-counter supplements to keep "
    "your total cholesterol levels under control"
)
WRITTEN = (
    "### Lipid Handling\n\nAndrogen use drives LDL upward, which is why ancillary compounds "
    "and over-the-counter support are usually discussed alongside a cycle rather than after "
    "one. The reported effect is on the lipid panel specifically."
)


class _Config:
    """Only what SectionWriter reads, so a threshold test pins the threshold."""

    def __init__(self, **overrides: Any) -> None:
        self.values: dict[str, Any] = {
            "generation.writer_model": "test-writer",
            "generation.writer_temperature": 0.0,
            "generation.writer_num_predict": 2600,
            "generation.writer_seed": 7,
            "generation.writer_evidence_limit": 45,
            "generation.writer_backfill": True,
            "generation.evidence_excerpt_chars": 900,
            "generation.transcription.repair": True,
            "generation.transcription.repair_clipped": True,
            "generation.transcription.max_verbatim_ratio": 0.30,
            "generation.transcription.temperature": 0.4,
            "report.inline_evidence_ids": False,
        }
        self.values.update(overrides)

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)


class _Writer:
    """Returns each scripted answer in turn, and records the role it was asked as."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.roles: list[str] = []
        self.prompts: list[str] = []
        self.call_count = 0
        self.context_window = 32768

    def complete(self, model: str, prompt: str, *, role: str = "", **kwargs: Any) -> str:
        self.call_count += 1
        self.roles.append(role)
        self.prompts.append(prompt)
        return self.answers[min(self.call_count - 1, len(self.answers) - 1)]


def evidence(text: str, label: str = "E1") -> Evidence:
    item = Evidence(doc_id="doc-1", kind="chunk", text=text, payload={})
    item.label = label
    return item


def write(llm: _Writer, config: _Config, source: str = SOURCE, ped_context: str = ""):
    outline = Outline(
        section_id="interactions",
        subsections=[Subsection(title="Lipid Handling", focus="lipids", evidence_ids=["E1"])],
    )
    return SectionWriter(llm, config).write(
        drug="Masteron",
        section=SECTION,
        outline=outline,
        evidence=[evidence(source)],
        other_sections=["Overview"],
        already_covered=[],
        ped_context=ped_context,
    )


# -- the measurement ---------------------------------------------------------
def test_prose_written_from_the_evidence_does_not_read_as_copied():
    """The healthy case, which must not cost a second call.

    Same facts, same figures, different sentences. Across the 56 sections
    measured when this was written the median ratio was 0.01.
    """
    assert transcription_ratio(WRITTEN, SOURCE) < 0.05


def test_prose_lifted_from_the_evidence_reads_as_copied():
    copied = "### Lipid Handling\n\n" + SOURCE
    assert transcription_ratio(copied, SOURCE) > 0.80


def test_a_short_shared_phrase_is_not_a_transcription():
    """Eleven shared words are a term of art. Twelve are a sentence."""
    shared = "### T\n\nlow-density lipoprotein levels go up after increasing your anabolic intake"
    assert transcription_ratio(shared, SOURCE) == 0.0


def test_prose_shorter_than_the_window_scores_zero_rather_than_dividing_by_zero():
    assert transcription_ratio("### T\n\nShort.", SOURCE) == 0.0


# -- the retry ---------------------------------------------------------------
def test_the_writer_is_asked_again_when_it_transcribed_its_evidence():
    llm = _Writer("### Lipid Handling\n\n" + SOURCE, WRITTEN)
    written = write(llm, _Config())
    assert llm.call_count == 2
    assert llm.roles == ["writer", "transcription_repair"]
    assert written.transcription_repaired is True
    assert written.verbatim_ratio < 0.05
    assert SOURCE not in written.markdown


def test_a_clean_section_is_never_asked_again():
    """The cost guard. An ordinary section must not pay for this."""
    llm = _Writer(WRITTEN)
    written = write(llm, _Config())
    assert llm.call_count == 1
    assert llm.roles == ["writer"]
    assert written.transcription_repaired is False


def test_one_carried_clip_marker_is_enough_to_ask_again():
    """A clipped excerpt in the prose is certain rather than probable.

    `prompts._clip` is the only thing that writes this character, and it writes
    it onto an excerpt it had to cut. The overlap ratio here is nowhere near
    the threshold, and the section is still wrong.
    """
    leaked = (
        "### Lipid Handling\n\nAndrogen use raises LDL and users may find it necessary to"
        + CLIP_MARKER
        + " There are anecdotal reports of ancillary use alongside."
    )
    llm = _Writer(leaked, WRITTEN)
    written = write(llm, _Config())
    assert transcription_ratio(leaked, SOURCE) < 0.30, "not caught by the ratio"
    assert llm.call_count == 2
    assert written.clipped_spans == 0
    assert written.transcription_repaired is True


def test_a_second_attempt_that_copies_just_as_much_is_discarded():
    """A rewrite that fails the same way says the evidence is the problem.

    Keeping it would trade the first answer, which at least had the writer's
    whole attention, for an identical one that cost another call.
    """
    copied = "### Lipid Handling\n\n" + SOURCE
    llm = _Writer(copied, copied)
    written = write(llm, _Config())
    assert llm.call_count == 2
    assert written.transcription_repaired is False
    assert written.verbatim_ratio > 0.80, "the failure is still reported, not hidden"


def test_a_failed_rewrite_leaves_the_first_answer_in_place():
    """`_rewrite` returning nothing must not blank the section."""
    copied = "### Lipid Handling\n\n" + SOURCE
    llm = _Writer(copied, "")
    written = write(llm, _Config())
    assert written.markdown.startswith("### Lipid Handling")
    assert written.transcription_repaired is False


def test_the_retry_can_be_switched_off_to_measure_without_paying():
    llm = _Writer("### Lipid Handling\n\n" + SOURCE)
    written = write(llm, _Config(**{"generation.transcription.repair": False}))
    assert llm.call_count == 1
    assert written.transcription_repaired is False
    assert written.verbatim_ratio > 0.80, "measured even when it is not repaired"


def test_the_threshold_is_the_configured_one():
    copied = "### Lipid Handling\n\n" + SOURCE
    llm = _Writer(copied, WRITTEN)
    written = write(llm, _Config(**{"generation.transcription.max_verbatim_ratio": 0.99}))
    assert llm.call_count == 1, "0.81 is below a 0.99 threshold"
    assert written.transcription_repaired is False


# -- what the dossier records ------------------------------------------------
def test_the_dossier_records_the_ratio_even_for_a_clean_section():
    """A healthy run has to say so, or a quiet field means nothing."""
    written = write(_Writer(WRITTEN), _Config())
    record = written.as_dict()
    assert record["verbatim_ratio"] == 0.0
    assert record["clipped_spans"] == 0
    assert record["transcription_repaired"] is False


def test_the_retry_prompt_names_the_failure_and_keeps_the_original_task():
    llm = _Writer("### Lipid Handling\n\n" + SOURCE, WRITTEN)
    write(llm, _Config())
    retry = llm.prompts[1]
    assert "in your own sentences" in retry
    assert "Interactions" in retry, "the second attempt still writes the same section"
    assert llm.prompts[0] in retry


# -- PED.md leaking into prose ------------------------------------------------
def test_audience_context_copied_into_prose_is_detected():
    """The guard gap the first bulk run exposed, and it is a grounding defect.

    `PED.md` is passed in full to the planner, coverage checker, organizer and
    writer as audience context, and is never chunked, embedded or indexed --
    `tests/test_pipeline.py` enforces that, and `agents.md` says it "cannot
    ground a claim by construction". It cannot. What nothing stopped was the
    writer *copying* it into the draft, where the text is simultaneously
    ungrounded and invisible: `transcription_ratio` compares the body against the
    evidence block, and PED.md is not in the evidence block.

    Measured over the first 36 reports of the 2026-09-06 run, by 8-word shingle:
    nine carried some overlap, and `dhb` carried a **63-word contiguous run** --
    two whole PED.md paragraphs published as if they were corpus-derived prose.
    """
    from dmm.generation.section_writer import audience_overlap

    ped = (
        "Users may value adequate red cell and hemoglobin status because of the "
        "association with oxygen delivery and work capacity. At the same time they "
        "commonly want hematocrit and related CBC markers to remain out of an "
        "excessive range."
    )
    lifted = (
        "The compound raises red cell mass. Users may value adequate red cell and "
        "hemoglobin status because of the association with oxygen delivery and work "
        "capacity. Sources describe this as dose dependent."
    )

    assert audience_overlap(lifted, ped) >= 12


def test_prose_that_merely_shares_a_technical_phrase_is_not_flagged():
    """A short shared phrase is the vocabulary of the field, not copying.

    Measured on the same run: the reports that only brushed PED.md shared runs of
    nine and ten words, which is what "blood pressure, lipids, glucose handling"
    costs any document about this subject. The threshold has to sit above that.
    """
    from dmm.generation.section_writer import audience_overlap

    ped = (
        "Users commonly want to keep blood pressure, lipids, glucose handling, "
        "HbA1c, and insulin sensitivity favorable while pursuing performance."
    )
    ordinary = (
        "Sources describe effects on blood pressure, lipids, glucose handling and "
        "insulin sensitivity, and disagree about the size of each."
    )

    assert audience_overlap(ordinary, ped) < 12


def test_an_empty_audience_document_flags_nothing():
    from dmm.generation.section_writer import audience_overlap

    assert audience_overlap("any prose at all, of any length whatsoever", "") == 0


PED = (
    "Users may value adequate red cell and hemoglobin status because of the "
    "association with oxygen delivery and work capacity, and at the same time "
    "want hematocrit to remain out of an excessive range."
)


def test_the_writer_is_asked_again_when_it_copied_the_audience_document():
    """The retry the first bulk run showed was missing.

    `dhb` published a 45-word run of PED.md as if it were corpus prose. Nothing
    caught it: the audience document is not in the evidence block, so the
    transcription ratio scores such a section clean.
    """
    llm = _Writer("### Lipid Handling" + chr(10)*2 + PED, WRITTEN)
    written = write(llm, _Config(), ped_context=PED)

    assert llm.roles == ["writer", "audience_leak_repair"]
    assert written.audience_overlap_words < 12
    assert PED not in written.markdown


def test_a_section_that_never_touched_the_audience_document_is_not_retried():
    llm = _Writer(WRITTEN, WRITTEN)
    written = write(llm, _Config(), ped_context=PED)

    assert llm.roles == ["writer"]
    assert written.audience_overlap_words < 12


def test_a_retry_that_copies_the_audience_document_again_is_discarded():
    """Accept-only-if-better, the same rule the transcription repair uses."""
    llm = _Writer("### Lipid Handling" + chr(10)*2 + PED, "### Lipid Handling" + chr(10)*2 + PED)
    written = write(llm, _Config(), ped_context=PED)

    assert llm.roles == ["writer", "audience_leak_repair"]
    assert written.audience_overlap_words >= 12, "the collision is still recorded"


def test_the_audience_guard_can_be_switched_off():
    config = _Config(**{"generation.audience_overlap.repair": False})
    llm = _Writer("### Lipid Handling" + chr(10)*2 + PED, WRITTEN)
    written = write(llm, config, ped_context=PED)

    assert llm.roles == ["writer"]
    assert written.audience_overlap_words >= 12, "still measured, just not repaired"

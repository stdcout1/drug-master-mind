"""Grounded claims: what the organizer may promote, and what the writer must keep.

The failure these exist for is specific. A wiki monograph opens with a header
block -- chemical formula, molecular weight, active life, anabolic/androgenic
ratio -- and the pharmacokinetics section needs exactly one of those numbers.
Retrieval found the chunk and ranked it fourth of forty-five. The organizer put
it in its exclusions, backfill returned it as one of forty-five equally weighted
lines, and `2-3 days` never reached the prose while the organizer's own coverage
note said no active-life figure was available.

So the tests here are about the two halves of that: an organizer that can say
"this figure has to survive" and have the claim checked against the corpus, and
a writer that receives the survivors at a salience the other forty-four items do
not have -- without any of the forty-four being taken away from it.
"""

from __future__ import annotations

import json
import re

from dmm.generation.grounding import (
    DEFAULT_TERM_OVERLAP,
    validate_detail,
    validate_details,
)
from dmm.generation.organizer import Outline, Subsection
from dmm.generation.prompts import BELONGS_ELSEWHERE, IRRELEVANT, RESERVE
from dmm.retrieval.hybrid_retriever import Evidence

from tests.conftest import ScriptedLLM, ingest, open_retriever, write_transcript
from tests.test_pipeline import PED_PHRASE, make_builder

# The shape that motivates all of this: several numbers in one header block, of
# which a pharmacokinetics section wants precisely one.
HEADER_BLOCK = (
    "Chemical Formula: C20 H24 O3 Molecular Weight of Base: 270.3706 "
    "Active life: 2-3 days Anabolic/Androgenic ratio: 500/500"
)

# A transcript passage whose neighbouring context carries figures the retrieved
# sentence does not. This is the second half of the same problem.
RETRIEVED = "the hexahydrobenzocarbonate half-life is eight days at a typical dose"
NEARBY = (
    "The half-life of the acetate ester is between one to three days. "
    "The enanthate ester has a half-life between 4.5 to 10.5 days."
)


def chunk(label: str, text: str, *, before: str = "", after: str = "", **payload) -> Evidence:
    item = Evidence(
        doc_id=f"doc-{label}",
        kind="chunk",
        text=text,
        payload={"context_before": before, "context_after": after, **payload},
    )
    item.label = label
    return item


# -- validation, in isolation ------------------------------------------------
def test_a_key_detail_binds_to_its_evidence():
    detail, rejected = validate_detail(
        {
            "detail": "The compound has a reported active life of 2-3 days.",
            "evidence_ids": ["E4"],
            "supporting_spans": ["Active life: 2-3 days"],
        },
        {"E4": chunk("E4", HEADER_BLOCK)},
    )
    assert rejected is None
    assert detail is not None
    assert detail.evidence_ids == ["E4"]
    assert detail.spans[0].text == "Active life: 2-3 days"
    assert detail.spans[0].origin == "text"


def test_a_span_must_appear_in_the_evidence_it_cites():
    """A real span quoted against the wrong item is not grounding."""
    detail, rejected = validate_detail(
        {
            "detail": "The compound has a reported active life of 2-3 days.",
            "evidence_ids": ["E17"],
            "supporting_spans": ["Active life: 2-3 days"],
        },
        {"E17": chunk("E17", "A completely unrelated passage about training volume.")},
    )
    assert detail is None
    assert rejected["reason"] == "no supporting span appears in the cited evidence"
    assert rejected["evidence_ids"] == ["E17"]


def test_an_ungrounded_detail_is_discarded_and_recorded():
    kept, rejected = validate_details(
        [
            {
                "detail": "The compound has a reported active life of 2-3 days.",
                "evidence_ids": ["E4"],
                "supporting_spans": ["Active life: 2-3 days"],
            },
            {
                "detail": "The compound is hepatotoxic at clinical doses.",
                "evidence_ids": ["E4"],
                "supporting_spans": ["causes measurable liver injury"],
            },
        ],
        {"E4": chunk("E4", HEADER_BLOCK)},
    )
    assert [item.detail for item in kept] == [
        "The compound has a reported active life of 2-3 days."
    ]
    assert len(rejected) == 1
    assert "hepatotoxic" in rejected[0]["detail"]


def test_eight_days_grounds_a_detail_written_as_8_days():
    """The transcript spells the number out; the plan writes it in digits."""
    detail, rejected = validate_detail(
        {
            "detail": "The hexahydrobenzocarbonate ester has a half-life of approximately 8 days.",
            "evidence_ids": ["E13"],
            "supporting_spans": ["hexahydrobenzocarbonate half-life is eight days"],
        },
        {"E13": chunk("E13", RETRIEVED)},
    )
    assert rejected is None
    assert detail is not None


def test_a_span_from_neighbouring_context_grounds_a_detail():
    """Retrieval landed one sentence away from the figure the section wanted.

    The acetate and enanthate half-lives are in the source text stored beside
    the retrieved passage, under the same chunk and source IDs. A detail quoting
    them is grounded, and the record says where the quote came from.
    """
    detail, rejected = validate_detail(
        {
            "detail": "The enanthate ester has a reported half-life between 4.5 and 10.5 days.",
            "evidence_ids": ["E13"],
            "supporting_spans": ["enanthate ester has a half-life between 4.5 to 10.5 days"],
        },
        {"E13": chunk("E13", RETRIEVED, before=NEARBY)},
    )
    assert rejected is None
    assert detail.spans[0].origin == "context"


def test_a_detail_may_not_go_further_than_the_evidence():
    """The precision half.

    The span is real and neither phrase carries a number, so nothing about the
    quotation is wrong. What is wrong is that the corpus establishes
    accumulation and the plan claims steady state, and a writer told to preserve
    the detail would then write a pharmacological fact the corpus does not have.
    """
    detail, rejected = validate_detail(
        {
            "detail": "Repeated dosing reaches steady state over the course of a cycle.",
            "evidence_ids": ["E9"],
            "supporting_spans": ["repeated administration causes accumulation"],
        },
        {"E9": chunk("E9", "With repeated administration causes accumulation in tissue.")},
    )
    assert detail is None
    assert "does not" not in rejected["reason"]
    assert "comes from the cited evidence" in rejected["reason"]


def test_the_overlap_floor_separates_an_overreach_from_a_paraphrase():
    """Calibration, pinned against the four cases it was measured on.

    The floor is a backstop, not a paraphrase detector, and the first version of
    it was set high enough to throw away every real paraphrase in a section.
    A paraphrase uses different words -- that is what makes it a paraphrase --
    so what this can separate is "worded differently" from "about something
    else", and the gap between those two populations is where the threshold sits.
    """
    from dmm.generation.grounding import _term_overlap

    overreach = _term_overlap(
        "Repeated dosing reaches steady state over the course of a cycle.",
        "With repeated administration causes accumulation in tissue.",
    )
    paraphrase = _term_overlap(
        "Trenbolone does not aromatize into estrogen because its C9-C10 double bond "
        "prevents the structural change required for conversion.",
        "The c9-10 double bond is the reason that trenbolone has no estrogenic activity. "
        "This bond is necessary for the aromatization of the A ring to be possible and by "
        "occupying this bond, no aromatization can occur.",
    )
    assert overreach < DEFAULT_TERM_OVERLAP <= paraphrase
    assert paraphrase - overreach > 0.15, "the two populations must not be adjacent"


def test_endings_do_not_make_a_paraphrase_look_invented():
    """"aromatization" and "aromatize" are one word for this purpose."""
    from dmm.generation.grounding import stemmed_terms

    assert stemmed_terms("aromatize") & stemmed_terms("no aromatization can occur")
    assert stemmed_terms("estrogen") & stemmed_terms("has no estrogenic activity")
    assert stemmed_terms("detection") & stemmed_terms("it is detectable for days")
    # Identifiers are not words and keep their exact form.
    assert "igf-1" in stemmed_terms("raises IGF-1 in muscle")
    assert "2-3" in stemmed_terms("active life 2-3 days")


def test_a_number_the_evidence_does_not_have_is_rejected():
    detail, rejected = validate_detail(
        {
            "detail": "The anabolic to androgenic ratio is 400/400.",
            "evidence_ids": ["E4"],
            "supporting_spans": ["Anabolic/Androgenic ratio: 500/500"],
        },
        {"E4": chunk("E4", HEADER_BLOCK)},
    )
    assert detail is None
    assert "400" in rejected["reason"]


def test_ped_context_cannot_ground_a_key_detail():
    """PED.md is audience context and is never an Evidence object.

    The guard is structural rather than a rule the organizer has to remember:
    validation only ever matches spans against retrieved evidence, so a span
    copied out of the audience document has nothing to match against.
    """
    detail, rejected = validate_detail(
        {
            "detail": "The compound raises IGF-1 signalling in growth hormone users.",
            "evidence_ids": ["E4"],
            "supporting_spans": [PED_PHRASE],
        },
        {"E4": chunk("E4", HEADER_BLOCK)},
    )
    assert detail is None
    assert rejected["reason"] == "no supporting span appears in the cited evidence"


def test_a_detail_citing_an_unknown_evidence_id_is_dropped():
    detail, rejected = validate_detail(
        {
            "detail": "Something about the compound.",
            "evidence_ids": ["E99"],
            "supporting_spans": ["Active life: 2-3 days"],
        },
        {"E4": chunk("E4", HEADER_BLOCK)},
    )
    assert detail is None
    assert rejected["reason"] == "no valid evidence cited"


# -- through the pipeline ----------------------------------------------------
def seed(workspace):
    write_transcript(
        workspace / "transcripts",
        "header",
        "Compound reference sheet",
        [
            HEADER_BLOCK,
            "Metformin is discussed here as a comparison for the reference block. " * 2,
        ],
        drugs=["metformin"],
    )
    write_transcript(
        workspace / "transcripts",
        "esters",
        "Ester half-lives",
        [NEARBY, RETRIEVED, "Then the conversation moved on to injection frequency. " * 2],
        drugs=["metformin"],
    )
    write_transcript(
        workspace / "transcripts",
        "other",
        "Assorted questions",
        [
            "Someone asked about training splits and how much volume is useful. " * 2,
            "He noted that metformin may reduce IGF-1 signalling in some people. " * 2,
        ],
        drugs=["metformin"],
    )


def label_carrying(prompt: str, needle: str) -> str:
    """The evidence ID whose rendered block contains ``needle``."""
    position = prompt.index(needle)
    labels = [match for match in re.finditer(r"\[E\d+\]", prompt) if match.start() < position]
    assert labels, f"no evidence marker precedes {needle!r}"
    return labels[-1].group(0).strip("[]")


def organizer_promoting(detail: str, span: str, *, extra=None):
    """An organizer that promotes one grounded detail and sorts the rest."""

    def organize(prompt: str) -> dict:
        carrier = label_carrying(prompt, span)
        labels = sorted(
            {token.strip("[]") for token in re.findall(r"\[E\d+\]", prompt)},
            key=lambda label: int(label[1:]),
        )
        rest = [label for label in labels if label != carrier]
        return {
            "subsections": [
                {
                    "title": "What The Reference Block Says",
                    "focus": "the figures the section turns on",
                    "evidence_ids": [carrier],
                    "key_details": [
                        {"detail": detail, "evidence_ids": [carrier], "supporting_spans": [span]},
                        *(extra or []),
                    ],
                }
            ],
            "evidence_dispositions": {
                "reserve": rest[:1],
                "belongs_elsewhere": rest[1:2],
                "irrelevant": rest[2:],
            },
            "belongs_elsewhere": [],
            "tensions": [],
            "coverage_note": "",
        }

    return organize


DEFAULT_PROSE = "### What The Reference Block Says\n\nIts reported active life is 2-3 days."


def build(config, embedder, organize, *, writer=None):
    llm = ScriptedLLM(
        [
            (
                "general_queries",
                {
                    "general_queries": ["active life", "ester half life", "metformin"],
                    "ped_context_queries": [],
                },
            ),
            ("additional_queries", {"gaps": [], "additional_queries": []}),
            ("subsections", organize),
        ],
        text_response=writer or DEFAULT_PROSE,
    )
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




def writer_prompt(llm: ScriptedLLM) -> str:
    """The writing call, not a repair call that may have followed it."""
    return next(prompt for prompt in llm.text_prompts if "STRUCTURE TO FOLLOW" in prompt)


def commitments(prompt: str) -> str:
    """The writer's content-commitment block, without the evidence beneath it."""
    start = prompt.index("FACTUAL DETAILS THIS SECTION MUST CONTAIN")
    return prompt[start : prompt.index("THE OTHER SECTIONS OF THIS DOCUMENT", start)]


def test_promoting_the_active_life_does_not_make_the_ratio_mandatory(config, embedder, workspace):
    """Only what the organizer chose is a commitment.

    Both numbers are in the same header block and both reach the writer. One is
    what the section is about; the other is why "preserve every figure in the
    evidence" is the wrong instruction -- it would put a molecular weight and an
    anabolic/androgenic ratio into a pharmacokinetics section, and into every
    other section that retrieved the same chunk.
    """
    seed(workspace)
    ingest(config, embedder)
    result, llm = build(
        config,
        embedder,
        organizer_promoting(
            "The compound has a reported active life of 2-3 days.", "Active life: 2-3 days"
        ),
    )

    block = commitments(writer_prompt(llm))
    assert "2-3 days" in block
    assert "500/500" not in block, "an unpromoted figure in the same chunk is not a commitment"
    assert "270.3706" not in block
    # ...and the unpromoted figures are still available, just not required.
    assert "500/500" in writer_prompt(llm)

    details = result.outline.key_details()
    assert len(details) == 1
    assert details[0].spans[0].text == "Active life: 2-3 days"


def test_a_promoted_detail_appears_above_the_evidence_block(config, embedder, workspace):
    """Two levels of salience, in that order: commitments, then the broad pool."""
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
    assert prompt.index("FACTUAL DETAILS THIS SECTION MUST CONTAIN") < prompt.index("\nEVIDENCE:")
    block = commitments(prompt)
    assert 'source wording: "Active life: 2-3 days"' in block
    assert "floor, not a ceiling" in block


def test_reserve_evidence_is_backfilled_not_deleted(config, embedder, workspace):
    """The organizer decides structure, not what the section may know."""
    seed(workspace)
    ingest(config, embedder)
    result, llm = build(
        config,
        embedder,
        organizer_promoting(
            "The compound has a reported active life of 2-3 days.", "Active life: 2-3 days"
        ),
    )

    limit = int(config.get("generation.writer_evidence_limit"))
    assert len(result.evidence) > 3, "the test is meaningless without several items"
    assert len(result.written.evidence_ids) == min(limit, len(result.evidence))
    dispositions = result.outline.evidence_dispositions
    assert set(dispositions.values()) >= {RESERVE, BELONGS_ELSEWHERE, IRRELEVANT}
    # Every disposition still arrives, including the one the organizer rejected.
    for label in result.outline.ids_with(IRRELEVANT):
        assert label in result.written.evidence_ids


def test_belongs_elsewhere_evidence_is_never_a_commitment(config, embedder, workspace):
    """It arrives labelled as another section's material, and required of nothing."""
    seed(workspace)
    ingest(config, embedder)
    result, llm = build(
        config,
        embedder,
        organizer_promoting(
            "The compound has a reported active life of 2-3 days.", "Active life: 2-3 days"
        ),
    )

    elsewhere = result.outline.ids_with(BELONGS_ELSEWHERE)
    assert elsewhere, "the stub organizer files one item here"
    prompt = writer_prompt(llm)
    block = commitments(prompt)
    for label in elsewhere:
        assert f"[{label}]" in prompt
        assert f"[{label}]" not in block
    assert "ANOTHER SECTION'S MATERIAL" in prompt


def test_an_unassigned_item_is_held_in_reserve_not_rejected(config, embedder, workspace):
    """Silence from the organizer is not a rejection."""
    seed(workspace)
    ingest(config, embedder)

    def organize(prompt: str) -> dict:
        carrier = label_carrying(prompt, "Active life: 2-3 days")
        return {
            "subsections": [
                {"title": "One Thing", "focus": "one thing", "evidence_ids": [carrier]}
            ],
            "evidence_dispositions": {},
        }

    result, _ = build(config, embedder, organize)
    unmentioned = [
        label for label, value in result.outline.evidence_dispositions.items() if value == RESERVE
    ]
    assert unmentioned, "everything the organizer did not place should be reserve"
    assert not result.outline.ids_with(IRRELEVANT)


def test_provenance_survives_claims_and_hydration(config, embedder, workspace):
    """A promoted detail traces back to a chunk, a source, and a locator."""
    seed(workspace)
    ingest(config, embedder)
    result, _ = build(
        config,
        embedder,
        organizer_promoting(
            "The compound has a reported active life of 2-3 days.", "Active life: 2-3 days"
        ),
    )

    detail = result.outline.key_details()[0]
    cited = detail.evidence_ids[0]
    item = next(one for one in result.evidence if one.label == cited)
    record = item.provenance()
    assert record["evidence_id"] == cited
    assert record["chunk_id"] and record["doc_id"] == record["chunk_id"]
    assert record["source_id"] == "header"
    assert record["locator"]
    assert record["timestamp_start"]
    # The saved evidence is enough to rebuild the item without the index.
    restored = Evidence.from_provenance(record)
    assert restored.label == cited
    assert restored.doc_id == item.doc_id
    assert restored.payload["chunk_id"] == record["chunk_id"]


def test_the_claim_coverage_artifact_records_every_planned_detail(config, embedder, workspace):
    """Reading a failed report should not require re-running it."""
    seed(workspace)
    ingest(config, embedder)
    build(
        config,
        embedder,
        organizer_promoting(
            "The compound has a reported active life of 2-3 days.", "Active life: 2-3 days"
        ),
        writer="### What The Reference Block Says\n\nIts active life is 2-3 days.",
    )

    path = config.resolve("debug.dir") / "metformin" / "overview" / "claim_coverage.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    detail = record["before"]["details"][0]
    assert detail["status"] == "present"
    assert detail["evidence_ids"]
    assert detail["supporting_spans"][0]["text"] == "Active life: 2-3 days"
    assert detail["number_anchors"] == ["2-3"]
    assert detail["missing_numbers"] == []


def test_a_missing_detail_triggers_a_targeted_revision(config, embedder, workspace):
    """The writer can still drop a figure. That is a repair, not a re-roll.

    Lowering the temperature makes this rarer; it does not make the pipeline
    robust to it. The check is deterministic and free, and the revision sees the
    prose it already produced rather than starting the section again.
    """
    seed(workspace)
    ingest(config, embedder)

    dropped = "### What The Reference Block Says\n\nThe compound has a short active life."
    kept = "### What The Reference Block Says\n\nThe compound has a reported active life of 2-3 days."

    def writer(prompt: str) -> str:
        return kept if "MISSING DETAILS" in prompt else dropped

    result, llm = build(
        config,
        embedder,
        organizer_promoting(
            "The compound has a reported active life of 2-3 days.", "Active life: 2-3 days"
        ),
        writer=writer,
    )

    assert any("MISSING DETAILS" in prompt for prompt in llm.text_prompts), (
        "an omitted commitment must trigger the repair pass"
    )
    assert "2-3 days" in result.written.markdown
    record = result.claim_coverage
    assert record["before"]["by_status"] == {"missing": 1}
    assert record["after"]["by_status"] == {"present": 1}
    assert record["attempts"][0]["recovered"] == 1
    assert record["outcome"] == "revised"
    # The repair prompt is narrow: the prose it is fixing and the detail it lost.
    repair = next(prompt for prompt in llm.text_prompts if "MISSING DETAILS" in prompt)
    assert "Change as little as possible" in repair
    assert "[E1]" not in repair


def test_repair_can_be_switched_off(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    config.data["generation"]["claim_repair"]["enabled"] = False

    result, llm = build(
        config,
        embedder,
        organizer_promoting(
            "The compound has a reported active life of 2-3 days.", "Active life: 2-3 days"
        ),
        writer="### What The Reference Block Says\n\nThe compound has a short active life.",
    )
    assert not any("MISSING DETAILS" in prompt for prompt in llm.text_prompts)
    assert result.claim_coverage["before"]["by_status"] == {"missing": 1}
    assert result.claim_coverage["outcome"] == "skipped"


def test_a_section_with_no_promoted_details_costs_no_extra_call(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)

    def organize(prompt: str) -> dict:
        labels = sorted(
            {token.strip("[]") for token in re.findall(r"\[E\d+\]", prompt)},
            key=lambda label: int(label[1:]),
        )
        return {"subsections": [{"title": "All Of It", "focus": "x", "evidence_ids": labels}]}

    result, llm = build(config, embedder, organize)
    assert len(llm.text_prompts) == 1
    assert result.claim_coverage["before"]["planned_details"] == 0
    assert "FACTUAL DETAILS" not in writer_prompt(llm)


def test_the_outline_artifact_carries_claims_dispositions_and_rejections(
    config, embedder, workspace
):
    seed(workspace)
    ingest(config, embedder)
    build(
        config,
        embedder,
        organizer_promoting(
            "The compound has a reported active life of 2-3 days.",
            "Active life: 2-3 days",
            extra=[
                {
                    "detail": "The compound is a potent hepatotoxin.",
                    "evidence_ids": ["E1"],
                    "supporting_spans": ["destroys hepatocytes within weeks"],
                }
            ],
        ),
    )

    path = config.resolve("debug.dir") / "metformin" / "overview" / "outline.json"
    outline = json.loads(path.read_text(encoding="utf-8"))
    detail = outline["subsections"][0]["key_details"][0]
    assert detail["detail"].endswith("active life of 2-3 days.")
    assert detail["supporting_spans"][0]["origin"] == "text"
    assert outline["rejected_details"][0]["detail"] == "The compound is a potent hepatotoxin."
    assert set(outline["evidence_dispositions"]) == {
        "assigned",
        "reserve",
        "belongs_elsewhere",
        "irrelevant",
    }
    # The old key stays, derived, so anything already reading a dossier still
    # sees "everything the organizer did not assign".
    dispositions = outline["evidence_dispositions"]
    assert set(outline["excluded_evidence_ids"]) == set(
        dispositions["reserve"] + dispositions["belongs_elsewhere"] + dispositions["irrelevant"]
    )
    assert not set(outline["excluded_evidence_ids"]) & set(dispositions["assigned"])


def test_an_outline_built_without_dispositions_still_feeds_the_writer():
    """A hand-built or replayed outline must not starve the writer."""
    from dmm.generation.section_writer import select_writer_evidence

    evidence = [chunk("E1", "first"), chunk("E2", "second"), chunk("E3", "third")]
    outline = Outline(
        section_id="overview",
        subsections=[Subsection(title="T", focus="f", evidence_ids=["E2"])],
    )
    selected, dispositions = select_writer_evidence(
        evidence, outline, limit=10, backfill=[RESERVE, BELONGS_ELSEWHERE, IRRELEVANT]
    )
    assert [item.label for item in selected] == ["E2", "E1", "E3"]
    assert dispositions == {"E2": "assigned", "E1": RESERVE, "E3": RESERVE}


# -- what counts as a quotation ----------------------------------------------
SOURCE_SENTENCE = (
    "Post-injection pain in boldanone-deculinate (Equipoise) occurs unless the "
    "injection is made into virgin muscle."
)


def test_a_reordered_span_is_not_a_quotation():
    """Measured on a live equipoise run, and the worst kind of failure.

    The source says post-injection pain *occurs*. The extractor quoted
    "Boldanone-deculinate (Equipoise) is post-injection pain free" — seven of its
    eight words are in the passage, so the bag-of-words fallback scored 88% and
    published, as a verbatim quotation, a sentence saying the opposite of the
    source. Reordering is precisely what a bag cannot see.
    """
    from dmm.generation.grounding import span_in

    assert not span_in(
        "Boldanone-deculinate (Equipoise) is post-injection pain free.", SOURCE_SENTENCE
    )
    assert span_in(
        "Post-injection pain in boldanone-deculinate (Equipoise) occurs", SOURCE_SENTENCE
    ), "the real sentence is still a quotation of itself"


def test_a_mis_heard_word_still_grounds_its_quotation():
    """The fallback exists for Whisper, and it still works for Whisper.

    A transcript renders the compound phonetically and the model tidies it while
    copying. That is the case this path was built for and it must survive the
    ordering rule.
    """
    from dmm.generation.grounding import span_in

    source = "The half-life of Trendblone acetate is between one to three days."
    assert span_in("The half-life of Trenblone acetate is between one to three days.", source)


def test_a_paraphrase_is_not_a_quotation_however_true_it_is():
    """Measured: "Boldenone increases hematocrit and red blood cell production".

    The passage says so, in other words and another order. The claim may well be
    right; the string was never in the corpus, and `supporting_spans` is where a
    reviewer looks for the source's own wording.
    """
    from dmm.generation.grounding import span_in

    source = (
        "What you see with boldenone is that the hematocrit climbs, and production of "
        "red blood cells in the marrow is pushed along with it."
    )
    assert not span_in("Boldenone increases hematocrit and red blood cell production", source)


# -- reproducibility ---------------------------------------------------------
class RecordingLLM(ScriptedLLM):
    """A ScriptedLLM that keeps the sampling options it was called with."""

    def __init__(self) -> None:
        super().__init__([])
        self.options: list[dict] = []

    def structured(self, model, prompt, schema, *, default=None, **kwargs):
        self.options.append(dict(kwargs))
        return super().structured(model, prompt, schema, default=default, **kwargs)


def organize_once(config, seed):
    """Run the organizer once and return the options its model call carried."""
    from dmm.generation.organizer import ContentOrganizer

    config.data["generation"]["organizer_seed"] = seed
    llm = RecordingLLM()
    ContentOrganizer(llm, config).organize(
        drug="metformin",
        section=config.sections()[0],
        evidence=[chunk("E1", HEADER_BLOCK)],
        other_sections=[],
        ped_context="",
    )
    assert llm.options, "the organizer should have made its call"
    return llm.options[0]


def test_the_organizer_plan_is_seeded_the_way_the_prose_is(config):
    """The plan is an output too, and it was the last unseeded one.

    Every promoted detail already survives into the prose, so what varied
    between runs was *which* details the organizer chose -- a planning variance,
    and one that makes any later organizer change impossible to attribute.
    """
    assert organize_once(config, 20260831)["seed"] == 20260831
    # Null keeps Ollama's own choice rather than pinning it to an arbitrary
    # integer, which is what `writer_seed` does one stage later.
    assert organize_once(config, None)["seed"] is None


def test_the_shipped_configuration_declares_an_organizer_seed():
    """Present and pinned, beside `writer_seed`: see
    `test_the_shipped_configuration_declares_all_three_seeds` in
    `test_metadata.py` for why null stopped being the shipped default.
    """
    import yaml

    from pathlib import Path

    shipped = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "config" / "pipeline.yaml").read_text(
            encoding="utf-8"
        )
    )
    generation = shipped["generation"]
    assert "organizer_seed" in generation
    assert isinstance(generation["organizer_seed"], int)
    assert isinstance(generation["writer_seed"], int)


# -- the subsection-title guard ----------------------------------------------
def _outline(*titles):
    return {
        "subsections": [
            {"title": title, "focus": "f", "evidence_ids": ["E1"]} for title in titles
        ]
    }


class TitleLLM(ScriptedLLM):
    """Answers the first organizer call and the retry differently."""

    def __init__(self, first, retry):
        super().__init__([])
        self.first, self.retry = first, retry
        self.roles: list[str] = []
        self.prompts: list[str] = []

    def structured(self, model, prompt, schema, *, default=None, **kwargs):
        self.roles.append(kwargs.get("role", ""))
        self.prompts.append(prompt)
        return self.retry if kwargs.get("role") == "organizer_title_repair" else self.first


def _organize(config, llm, already_covered):
    from dmm.generation.organizer import ContentOrganizer

    return ContentOrganizer(llm, config).organize(
        drug="metformin",
        section=config.sections()[0],
        evidence=[chunk("E1", HEADER_BLOCK)],
        other_sections=[],
        ped_context="",
        already_covered=already_covered,
    )


def test_a_reused_subsection_title_is_retried_once_and_the_better_answer_kept(config):
    """The deterministic backstop for a prompt instruction that is already there.

    17 of the reports on disk reuse a `###` title and halotestin repeats one six
    times, across six different sections -- so the prompt telling the organizer
    not to is not enough on its own by the ninth section, when `already_covered`
    is forty lines long.
    """
    llm = TitleLLM(_outline("Renal clearance"), _outline("Renal clearance in older adults"))
    outline = _organize(config, llm, ["Pharmacokinetics — Renal clearance"])

    assert llm.roles == ["organizer", "organizer_title_repair"], "exactly one retry"
    assert [s.title for s in outline.subsections] == ["Renal clearance in older adults"]
    assert outline.title_repairs == 1
    assert outline.colliding_titles == []


def test_the_retry_names_the_titles_that_collided(config):
    """A retry that does not say what was wrong is just a second sample."""
    llm = TitleLLM(_outline("Renal clearance"), _outline("Renal clearance in older adults"))
    _organize(config, llm, ["Pharmacokinetics — Renal clearance"])

    assert "Renal clearance" in llm.prompts[1]
    assert llm.prompts[1] != llm.prompts[0], "the retry prompt carries the warning"


def test_a_retry_that_collides_just_as_much_is_discarded(config):
    """Same rule as the transcription repair: keep it only if strictly better.

    A second answer that repeats the title has said the evidence wants that
    heading, and the first at least had an unprefixed prompt.
    """
    llm = TitleLLM(_outline("Renal clearance"), _outline("Renal clearance"))
    outline = _organize(config, llm, ["Pharmacokinetics — Renal clearance"])

    assert llm.roles == ["organizer", "organizer_title_repair"]
    assert [s.title for s in outline.subsections] == ["Renal clearance"], "the first answer stands"
    assert outline.title_repairs == 0
    assert outline.colliding_titles == ["Renal clearance"], "and the collision is still recorded"


def test_a_near_duplicate_title_counts_as_a_collision(config):
    """85 near-duplicate pairs sit beside the 51 exact repeats on disk, and
    the prompt names near-duplicates explicitly, so the guard has to see them.
    """
    llm = TitleLLM(_outline("Renal clearance and excretion"), _outline("Excretion in older adults"))
    outline = _organize(config, llm, ["Pharmacokinetics — Renal clearance excretion"])

    assert outline.title_repairs == 1


def test_an_unrelated_title_costs_no_extra_call(config):
    """The guard is free on the sections that do not need it."""
    llm = TitleLLM(_outline("Hepatic metabolism"), _outline("unused"))
    outline = _organize(config, llm, ["Pharmacokinetics — Renal clearance"])

    assert llm.roles == ["organizer"], "no retry when nothing collides"
    assert outline.title_repairs == 0


def test_the_title_guard_can_be_switched_off(config):
    config.data["generation"].setdefault("subsection_titles", {})["repair"] = False
    llm = TitleLLM(_outline("Renal clearance"), _outline("Renal clearance in older adults"))
    outline = _organize(config, llm, ["Pharmacokinetics — Renal clearance"])

    assert llm.roles == ["organizer"]
    assert outline.title_repairs == 0
    assert outline.colliding_titles == ["Renal clearance"], "still measured, just not repaired"


def test_a_failed_retry_leaves_the_first_outline_standing(config):
    """The guard must never cost a section its structure.

    It is an optional improvement on a plan that is already usable, so a model
    error during the retry falls back to the first answer rather than
    propagating. The collision is still recorded, because "tried and failed" and
    "never ran" are different states.
    """
    from dmm.models.ollama_client import ModelError

    class FailingRetry(TitleLLM):
        def structured(self, model, prompt, schema, *, default=None, **kwargs):
            if kwargs.get("role") == "organizer_title_repair":
                self.roles.append(kwargs.get("role", ""))
                raise ModelError("the model fell over")
            return super().structured(model, prompt, schema, default=default, **kwargs)

    llm = FailingRetry(_outline("Renal clearance"), _outline("unused"))
    outline = _organize(config, llm, ["Pharmacokinetics — Renal clearance"])

    assert [s.title for s in outline.subsections] == ["Renal clearance"]
    assert outline.title_repairs == 0
    assert outline.colliding_titles == ["Renal clearance"]


def test_a_title_repeated_inside_one_section_is_a_collision_too(config):
    """The gap the first live run found, and the premise that was wrong.

    The guard was built on a measurement over the reports then on disk: 51 exact
    repeated titles, every one of them across sections and none within one. So
    it only compared a section's titles against `already_covered`.

    The first report generated after it shipped broke that. `overview` came back
    with 21 subsections, two of them titled "Reason for Use: Fat Loss via Beta-2
    Adrenergic Receptors" — a duplicate the guard could not see, because it was
    never compared against its own section.
    """
    llm = TitleLLM(
        _outline("Fat loss via beta-2 receptors", "Fat loss via beta-2 receptors"),
        _outline("Fat loss via beta-2 receptors", "Cognitive effects"),
    )
    outline = _organize(config, llm, [])

    assert llm.roles == ["organizer", "organizer_title_repair"], (
        "a section repeating itself must be retried even with nothing covered before"
    )
    assert [s.title for s in outline.subsections] == [
        "Fat loss via beta-2 receptors",
        "Cognitive effects",
    ]
    assert outline.title_repairs == 1


def test_the_first_use_of_a_title_is_not_itself_a_collision(config):
    """Only the repeat is flagged, or every section would look like a collision."""
    llm = TitleLLM(_outline("Absorption", "Excretion", "Half-life"), _outline("unused"))
    outline = _organize(config, llm, [])

    assert llm.roles == ["organizer"]
    assert outline.colliding_titles == []


def test_a_near_duplicate_inside_one_section_is_caught(config):
    """Same threshold as the cross-section check; one notion of 'too similar'."""
    llm = TitleLLM(
        _outline("Hematologic burden and erythropoiesis", "Hematologic burden and erythropoiesis risk"),
        _outline("Hematologic burden", "Erythropoiesis modulation"),
    )
    outline = _organize(config, llm, [])

    assert outline.title_repairs == 1


# -- facts an earlier section already stated ---------------------------------
def _enable_stated_facts(config):
    config.data["generation"].setdefault("stated_facts", {})["enabled"] = True


def _organize_stated(config, llm, already_stated):
    from dmm.generation.organizer import ContentOrganizer

    return ContentOrganizer(llm, config).organize(
        drug="metformin",
        section=config.sections()[0],
        evidence=[chunk("E1", HEADER_BLOCK)],
        other_sections=[],
        ped_context="",
        already_covered=[],
        already_stated=already_stated,
    )


def test_the_organizer_is_told_which_facts_earlier_sections_already_stated(config):
    """The title guard bans a name; this bans repeating the fact under any name.

    94% of cross-section fact duplication carries titles that do not collide, so
    a guard that can only see titles cannot see it. What the organizer needs is
    the same up-front prohibition it already gets for titles, applied to the
    thing that is actually being repeated.
    """
    _enable_stated_facts(config)
    llm = TitleLLM(_outline("Renal clearance"), _outline("Renal clearance"))
    _organize_stated(config, llm, ["Metformin is cleared unchanged by the kidney."])

    assert "cleared unchanged by the kidney" in llm.prompts[0]


def test_nothing_is_added_when_no_earlier_section_stated_anything(config):
    """The first section has no earlier section, and must not be told it has.

    `already_covered` is built the same way: an empty list renders no block at
    all rather than an empty heading the model has to interpret.
    """
    _enable_stated_facts(config)
    llm = TitleLLM(_outline("Renal clearance"), _outline("Renal clearance"))
    _organize_stated(config, llm, [])

    assert "ALREADY STATED" not in llm.prompts[0]


def test_compose_section_passes_stated_facts_through_to_the_organizer(config):
    """`replay` reaches the organizer through here, so the seam has to carry it.

    Without this the harness can only inject prior *titles*, which is the guard
    already shown to miss 94% of the duplication.
    """
    from dmm.generation.report_builder import ReportBuilder

    _enable_stated_facts(config)
    llm = TitleLLM(_outline("Renal clearance"), _outline("Renal clearance"))
    builder = ReportBuilder(config, retriever=None, llm=llm)
    builder.compose_section(
        drug="metformin",
        section=config.sections()[0],
        evidence=[chunk("E1", HEADER_BLOCK)],
        other_sections=[],
        already_stated=["Metformin is cleared unchanged by the kidney."],
        slug="metformin",
    )

    assert "cleared unchanged by the kidney" in llm.prompts[0]


def test_replay_accepts_repeated_stated_facts_on_the_command_line():
    """The experiment needs to hand one section the facts its predecessors used.

    `--covered` already does this for titles. Facts are longer and there are
    more of them, so this is repeatable for the same reason.
    """
    import rag_pipeline

    args = rag_pipeline.build_parser().parse_args(
        ["replay", "metformin", "overview", "--stated", "one fact", "--stated", "another"]
    )
    assert args.stated == ["one fact", "another"]


def test_stated_facts_are_not_named_unless_the_flag_is_on(config):
    """Measured and off, like `graph` and `hype`.

    A sweep of five compounds over three seeds put restatement at 78% without
    this and 79% with it, improving 7 of 15 paired runs -- a coin flip. Worse,
    where it appeared to work it had renamed subsections rather than chosen
    different facts. So it stays reachable and stays off, and the gate lives
    here rather than at the call site: no caller can switch it on by accident.
    """
    llm = TitleLLM(_outline("Renal clearance"), _outline("Renal clearance"))
    _organize_stated(config, llm, ["Metformin is cleared unchanged by the kidney."])

    assert "ALREADY STATED" not in llm.prompts[0]
    assert "cleared unchanged by the kidney" not in llm.prompts[0]

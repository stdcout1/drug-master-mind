"""Structured metadata: what the extractor is allowed to publish.

The frontmatter is machine-read, and a wrong number there is worse than a vague
sentence in prose, because nothing downstream will hedge it. So the tests here
are mostly about refusal: what happens when the model emits an ester the
evidence does not name, a dose the evidence does not contain, a frequency
nobody stated, or a figure a rat study supplied.

The animal-dosing case is the one to read first. `rats received 5 mg/kg/day` is
good evidence and belongs in the corpus and in a toxicology discussion. It is
not a reported human dose, and there are two independent reasons it cannot
become one: no context value in the schema describes an animal experiment, and
the human gate rejects a span carrying an animal term outright. Both are
asserted, because either alone would be one refactor away from silence.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

from dmm import report_frontmatter
from dmm.generation.metadata import (
    DOSE_CONTEXTS,
    METADATA_FIELDS,
    RISK_DOMAINS,
    Frequency,
    Quantity,
    StructuredMetadata,
    load_policy,
    read_quantity,
    weekly_amount,
)
from dmm.generation.grounding import (
    normalize,
    number_expressions,
    numeric_values,
    with_number_words,
)
from dmm.generation.metadata_extractor import MetadataExtractor, expand_queries
from dmm.generation.metadata_grounding import (
    amounts_in,
    frequency_from_span,
    term_in,
    split_unit_schedule,
    substance_entities,
    transcription_variant,
    validate_dose,
    names_compound,
    validate_ester,
    validate_marker,
    validate_pk,
    validate_term,
)
from dmm.generation.report_builder import ReportBuilder
from dmm.retrieval.hybrid_retriever import Evidence, RetrievalRun
from tests.conftest import ScriptedLLM, ingest, open_retriever, write_transcript

POLICY = load_policy(Path(__file__).resolve().parents[1] / "config" / "metadata_objectives.yaml")

PED_PHRASE = "Readers pursuing growth hormone protocols generally want high IGF-1 signalling"


def chunk(label: str, text: str, *, before: str = "", after: str = "", **payload) -> Evidence:
    item = Evidence(
        doc_id=f"chunk-{label}",
        kind="chunk",
        text=text,
        payload={
            "source_id": payload.pop("source_id", f"src-{label}"),
            "source_type": "transcript",
            "chunk_id": f"chunk-{label}",
            "locator": f"A video @ 00:0{label[-1]}:00-00:0{label[-1]}:30",
            "context_before": before,
            "context_after": after,
            **payload,
        },
    )
    item.label = label
    return item


def fact(label: str, text: str, **payload) -> Evidence:
    """A fact carries its parent chunk's identity, not one of its own."""
    item = Evidence(
        doc_id=f"fact-{label}",
        kind="fact",
        text=text,
        payload={
            "source_id": payload.pop("source_id", f"src-{label}"),
            "source_type": "wiki",
            "chunk_id": payload.pop("chunk_id", f"parent-chunk-{label}"),
            "locator": "Trenbolone profile > Esters",
            "category": "pharmacokinetics",
            "wiki_path": "steroids/trenbolone",
            **payload,
        },
    )
    item.label = label
    return item


def by_label(*items: Evidence) -> dict[str, Evidence]:
    return {item.label: item for item in items}


def ester(name: str, ids: list[str], spans: list[str], **extra) -> dict:
    return {"name": name, "evidence_ids": ids, "supporting_spans": spans, **extra}


# -- esters ------------------------------------------------------------------
UNDECYLENATE = (
    "Equipoise is boldenone undecylenate, and the undecylenate ester is what gives it "
    "such a long action in men who run it."
)
MULTI_ESTER = (
    "Trenbolone acetate is the common one, but trenbolone enanthate and trenbolone "
    "hexahydrobenzylcarbonate are both sold as well."
)


def test_one_ester_is_extracted_and_given_a_stable_id():
    evidence = by_label(chunk("E1", UNDECYLENATE))
    result, rejected = validate_ester(
        ester("Undecylenate", ["E1"], ["boldenone undecylenate"]),
        evidence,
        policy=POLICY,
        parent_terms=["boldenone", "equipoise"],
    )
    assert rejected is None
    assert result.id == "undecylenate"
    assert result.name == "Undecylenate"
    assert result.grounding.evidence_ids == ["E1"]


def test_the_parent_compound_is_not_part_of_the_ester_id():
    """`Boldenone undecylenate` and `Undecylenate` are one ester, not two.

    A backend mapping "Trenbolone Acetate" onto a parent and an ester depends on
    this: the id has to be the ester alone, however the source wrote the name.
    """
    evidence = by_label(chunk("E1", UNDECYLENATE))
    result, _ = validate_ester(
        ester("Boldenone undecylenate", ["E1"], ["boldenone undecylenate"]),
        evidence,
        policy=POLICY,
        parent_terms=["boldenone", "equipoise"],
    )
    assert result.id == "undecylenate"


def test_every_grounded_ester_survives():
    evidence = by_label(chunk("E1", MULTI_ESTER))
    found = []
    for name, span in (
        ("Acetate", "trenbolone acetate"),
        ("Enanthate", "trenbolone enanthate"),
        ("Hexahydrobenzylcarbonate", "trenbolone hexahydrobenzylcarbonate"),
    ):
        result, rejected = validate_ester(
            ester(name, ["E1"], [span]), evidence, policy=POLICY, parent_terms=["trenbolone"]
        )
        assert rejected is None, f"{name} was rejected: {rejected}"
        found.append(result.id)
    assert found == ["acetate", "enanthate", "hexahydrobenzylcarbonate"]


def test_a_spelling_variant_grounds_the_same_ester():
    """The corpus writes this ester at least three ways. It is one ester."""
    evidence = by_label(
        chunk("E1", "The hexahydrobenzyl carbonate ester releases far more slowly than acetate.")
    )
    result, rejected = validate_ester(
        ester("Hexahydrobenzylcarbonate", ["E1"], ["hexahydrobenzyl carbonate ester"]),
        evidence,
        policy=POLICY,
        parent_terms=["trenbolone"],
    )
    assert rejected is None
    assert result.id == "hexahydrobenzylcarbonate"


def test_a_compound_with_no_esters_gets_none_invented():
    """Metformin has no ester forms, and the evidence says nothing about any.

    The failure this guards is a model completing the shape of the schema from
    what it knows about drug classes rather than from the passages.
    """
    evidence = by_label(
        chunk("E1", "Metformin is a biguanide taken orally, usually as a 500 mg tablet with food.")
    )
    result, rejected = validate_ester(
        ester("Hydrochloride", ["E1"], ["Metformin is a biguanide"]),
        evidence,
        policy=POLICY,
        parent_terms=["metformin"],
    )
    assert result is None
    assert "not in the cited evidence" in rejected["reason"]


def test_a_peptide_behaves_the_same_way():
    evidence = by_label(
        chunk("E1", "BPC-157 is a pentadecapeptide given by subcutaneous injection in men.")
    )
    result, rejected = validate_ester(
        ester("Acetate", ["E1"], ["BPC-157 is a pentadecapeptide"]),
        evidence,
        policy=POLICY,
        parent_terms=["bpc-157"],
    )
    assert result is None
    assert rejected["field"] == "esters"


def test_a_garbled_ester_name_needs_a_second_source_before_it_is_promoted():
    """One mis-transcription must not become canonical metadata.

    The corpus really does contain "hexahydrobenzyl carbonate (hexabolon)". The
    passage stays retrievable and usable; what is refused is the claim that
    `hexabolon` names an ester.
    """
    evidence = by_label(chunk("E1", "He called it hexabolon, which is a name nobody else uses."))
    result, rejected = validate_ester(
        ester("Hexabolon", ["E1"], ["He called it hexabolon"]),
        evidence,
        policy=POLICY,
        parent_terms=["trenbolone"],
        source_count=lambda term: 1,
        min_sources_for_unlisted=2,
    )
    assert result is None
    assert "supported by 1 source" in rejected["reason"]

    promoted, rejected = validate_ester(
        ester("Hexabolon", ["E1"], ["He called it hexabolon"]),
        evidence,
        policy=POLICY,
        parent_terms=["trenbolone"],
        source_count=lambda term: 2,
        min_sources_for_unlisted=2,
    )
    assert rejected is None
    assert promoted.id == "hexabolon"


def test_a_different_ester_is_never_recorded_as_an_alias_of_this_one():
    """Observed on a real trenbolone run, and it merged three esters into one.

    Asked for aliases, the extractor listed `hexahydrobenzylcarbonate` and
    `hexahydrobenzocarbonate` under `acetate`. All three appear in the cited
    passage, so a presence check accepted all three. An alias now has to
    normalize onto the same id, which no other ester can.
    """
    evidence = by_label(chunk("E1", MULTI_ESTER))
    result, rejected = validate_ester(
        ester(
            "Acetate",
            ["E1"],
            ["Trenbolone acetate"],
            aliases=["hexahydrobenzylcarbonate", "enanthate", "Tren acetate"],
        ),
        evidence,
        policy=POLICY,
        parent_terms=["trenbolone", "tren"],
    )
    assert rejected is None
    assert result.id == "acetate"
    assert "hexahydrobenzylcarbonate" not in result.aliases
    assert "enanthate" not in result.aliases


def test_a_dose_cannot_be_attributed_to_an_ester_this_report_does_not_have():
    """Observed: a dose attributed to `nitrate` because the word was nearby.

    An attribution has to point at an ester the identity pass already accepted,
    or it is dropped. The dose survives; only the false attribution goes.
    """
    evidence = by_label(
        chunk(
            "E1",
            "Men usually run 200 mg per week and the nitrate content of the oil is irrelevant.",
        )
    )
    report, rejected = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["Men usually run 200 mg per week"],
            dose={"value": 200, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
            ester="nitrate",
        ),
        evidence,
        policy=POLICY,
        known_esters={"acetate": "Acetate"},
    )
    assert rejected is None
    assert report.ester == "", "an unknown ester attribution is dropped, not published"
    assert report.dose.as_dict() == {"value": 200, "unit": "mg"}
    assert "ester" not in report.as_frontmatter()


def test_a_dose_naming_two_routes_keeps_both():
    """Observed: every route in the first trenbolone run was silently dropped.

    The passages say "intramuscularly or subcutaneously". A singular route field
    could hold one of those, and the value `intramuscular/subcutaneous` matched
    no vocabulary key at all, so it held neither.
    """
    evidence = by_label(
        chunk(
            "E1",
            "For men, the sustainable dose is 50 to 75 milligrams intermuscularly or "
            "subcutaneously weekly.",
        )
    )
    report, rejected = validate_dose(
        dose(
            "author_opinion",
            ["E1"],
            ["50 to 75 milligrams intermuscularly or subcutaneously weekly"],
            dose={"min": 50, "max": 75, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
            routes=["intramuscular/subcutaneous"],
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.routes == ["intramuscular", "subcutaneous"]


def test_a_transcription_error_still_grounds_the_route():
    """The corpus writes "intermuscularly". It is not a word; it is this corpus."""
    evidence = by_label(
        chunk("E1", "Men take 100 mg intermuscularly once a week without much trouble.")
    )
    report, _ = validate_dose(
        dose(
            "community_report",
            ["E1"],
            ["100 mg intermuscularly once a week"],
            dose={"value": 100, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
            routes=["intramuscular"],
        ),
        evidence,
        policy=POLICY,
    )
    assert report.routes == ["intramuscular"]


def test_a_route_half_of_which_is_grounded_keeps_its_grounded_half():
    evidence = by_label(chunk("E1", "Men inject 100 mg subcutaneously once a week."))
    report, _ = validate_dose(
        dose(
            "community_report",
            ["E1"],
            ["inject 100 mg subcutaneously once a week"],
            dose={"value": 100, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
            routes=["intramuscular/subcutaneous"],
        ),
        evidence,
        policy=POLICY,
    )
    assert report.routes == ["subcutaneous"], "the ungrounded half goes, the grounded half stays"


def test_an_evidence_label_where_a_route_was_asked_for_says_so():
    """Measured: a metformin run answered `{"id": "E2"}` for every route it found.

    Beside `evidence_ids`, a field called `id` reads as "the identifier of the
    evidence". The spans were right — "Use: Oral biguanide" — and every route was
    thrown away as an unknown term, which is a misleading thing to record: it
    sends a reader hunting the vocabulary for a word nobody proposed.
    """
    evidence = by_label(chunk("E1", "Use: Oral biguanide taken by patients with food."))
    terms, rejected = validate_term(
        {"id": "E1", "evidence_ids": ["E1"], "supporting_spans": ["Use: Oral biguanide"]},
        evidence,
        field="routes",
        vocabulary=POLICY.routes,
    )
    assert terms is None
    assert rejected["reason"] == "an evidence label was given where a route name was asked for"

    # And the field it should have used is read.
    terms, rejected = validate_term(
        {"route": "oral", "evidence_ids": ["E1"], "supporting_spans": ["Use: Oral biguanide"]},
        evidence,
        field="routes",
        vocabulary=POLICY.routes,
    )
    assert rejected is None
    assert [term.id for term in terms] == ["oral"]


def test_injection_is_a_route_when_a_source_says_no_more_than_that():
    """A coarser claim is still a claim, and dropping it lost that it is parenteral.

    The extractor kept answering `injectable` and every one was discarded for not
    being a route name. "This is injected" is less than "intramuscular" and more
    than nothing, and it is what the passage said.
    """
    evidence = by_label(
        chunk("E1", "Trenbolone is an extremely potent injectable steroid that men run in cycles.")
    )
    terms, rejected = validate_term(
        {"id": "injectable", "evidence_ids": ["E1"], "supporting_spans": ["potent injectable steroid"]},
        evidence,
        field="routes",
        vocabulary=POLICY.routes,
    )
    assert rejected is None
    assert [term.id for term in terms] == ["injection"]


# -- compound locality on routes and forms ------------------------------------
# The catalog names a unit test needs. The real check reads all 434 records off
# `catalog/compounds.json`; four of them make the behaviour legible.
OTHERS = ["Testosterone", "Nandrolone Decanoate", "Anavar", "Insulin"]
TREN_TERMS = ["Trenbolone", "Tren", "Tren A", "Trenbolone Acetate", "Parabolan"]


def term(value: str, spans: list[str], *, field: str, drug=TREN_TERMS, others=OTHERS):
    evidence = by_label(chunk("E1", " ... ".join(spans)))
    return validate_term(
        {field[:-1]: value, "evidence_ids": ["E1"], "supporting_spans": spans},
        evidence,
        field=field,
        vocabulary=POLICY.routes if field == "routes" else POLICY.forms,
        compound_terms=drug,
        foreign_names=others,
        ester_ids=POLICY.ester_vocabulary,
    )


def test_a_route_the_span_gives_to_another_compound_is_refused():
    """Measured, and the reason this check exists.

    A trenbolone report published `injection` on the strength of a span reading
    "injection of oil-based testosterone". The claim is true — that is injected —
    and it is a claim about testosterone. Retrieval returns passages *about* a
    compound, which is not the same as every sentence in them being about it.
    """
    terms, rejected = term("injectable", ["Guys run injectable testosterone alongside it"], field="routes")
    assert terms is None
    assert rejected["reason"] == (
        "the quoted span attributes this route to 'Testosterone', not to this compound"
    )


def test_a_form_named_after_another_compound_is_refused():
    """Forms put the name before the term rather than after it.

    "testosterone pellets" and "injectable testosterone" are the same mistake
    written in opposite orders, so the clause is read rather than one side of it.
    """
    terms, rejected = term("pellet", ["Some use testosterone pellets implanted subcutaneously"], field="forms")
    assert terms is None
    assert "'Testosterone'" in rejected["reason"]


def test_the_compounds_own_span_passes_however_it_is_written():
    for value, span, field in (
        ("injectable", "Trenbolone is an extremely potent injectable steroid", "routes"),
        ("injection", "Trenbolone acetate injections are done daily", "routes"),
        ("pellet", "Trenbolone pellets are used as implants", "forms"),
    ):
        terms, rejected = term(value, [span], field=field)
        assert rejected is None, f"{span!r} rejected: {rejected}"
        assert terms


def test_a_span_naming_no_other_compound_is_not_judged():
    """The check refuses; it does not demand.

    A span has to name some *other* compound to be refused. Most do not — they
    say "it is injected intramuscularly", or they name a drug class — and
    requiring every span to repeat the compound's name would throw away most of
    the routes in the corpus to catch the few that are misattributed.
    """
    for value, span, field, drug in (
        ("oral", "Use: Oral biguanide taken by patients with food", "routes", ["Metformin"]),
        ("intramuscular", "It is injected intramuscularly once weekly", "routes", TREN_TERMS),
        ("tablet", "at a concentration of 500 milligrams per tablet", "forms", ["Metformin"]),
    ):
        terms, rejected = term(value, [span], field=field, drug=drug)
        assert rejected is None, f"{span!r} rejected: {rejected}"
        assert terms


def test_one_clean_span_is_enough_for_a_term():
    """The live trenbolone run's `injection` route, replayed.

    Three quotations supported it and only the third — "inject nandrolone
    decanoate" — belongs to another compound. A term supported by three spans is
    supported by any of them, and judging them as one joined string would have
    refused the two that were right.
    """
    terms, rejected = term(
        "injectable",
        ["Use daily injections", "inject every other day or even daily", "inject nandrolone decanoate"],
        field="routes",
    )
    assert rejected is None
    assert [item.id for item in terms] == ["injection"]


def test_a_span_far_from_the_route_word_does_not_refuse_it():
    """Only the clause the term sits in is read.

    "Oral tablets, unlike insulin injections, are cheap" is a claim about the
    oral tablets. The other compound is in a different clause and is not what
    `oral` was attributed to.
    """
    terms, rejected = term(
        "oral", ["Oral tablets, unlike insulin injections, are cheap"], field="routes", drug=["Metformin"]
    )
    assert rejected is None
    assert [item.id for item in terms] == ["oral"]


def test_the_compound_is_recognised_by_the_words_inside_its_aliases():
    """A catalog alias is "Boldenone Undecylenate" and a passage writes "boldenone".

    Those are the same compound, and comparing whole aliases alone would say they
    are not — which would refuse a report's own routes on its own evidence.
    """
    equipoise = ["Equipoise", "EQ", "Boldenone Undecylenate"]
    assert names_compound("an injectable boldenone preparation", equipoise, POLICY.ester_vocabulary)

    # An ester word is not distinctive: every esterified compound's alias list
    # carries one, so matching on `acetate` would read a passage about any
    # acetate as a passage about this one.
    assert not names_compound("testosterone acetate", ["Trenbolone Acetate"], POLICY.ester_vocabulary)


def test_a_short_catalog_name_is_not_used_to_refuse_anything():
    """`test`, `eq` and `gh` are ordinary words as often as they are names.

    Refusing a route because a span contains the word "test" would cost real
    information to catch nothing, so short names sit out this check.
    """
    terms, rejected = term(
        "oral", ["the test showed it is taken orally"], field="routes", drug=["Metformin"], others=["Test", "EQ"]
    )
    assert rejected is None
    assert [item.id for item in terms] == ["oral"]


def test_without_a_catalog_the_locality_check_does_not_run():
    """An empty foreign list means nothing is refused, not that nothing passes.

    The opposite of how a missing objectives file behaves, and deliberately: this
    list only ever removes items, so an empty one has to fail open or a missing
    catalog would silently empty every report's routes.
    """
    terms, rejected = term("injectable", ["injectable testosterone"], field="routes", others=[])
    assert rejected is None
    assert [item.id for item in terms] == ["injection"]


# -- substances the compound catalog does not record ---------------------------
# The locality vocabulary is `catalog/compounds.json`, and what it does not carry
# is a research chemical, a brand spelled differently, or an ordinary drug from
# outside this domain. Atomic facts already label those, so their entities are
# read as a second vocabulary for the same clause-level check.
def entity_fact(label: str, text: str, entities: list[str], source: str) -> Evidence:
    return fact(label, text, entities=entities, source_id=source)


def test_a_substance_two_sources_label_becomes_part_of_the_vocabulary():
    names = substance_entities(
        [
            entity_fact("E1", "Cardarine raises endurance.", ["cardarine"], "src-a"),
            entity_fact("E2", "Cardarine is taken orally.", ["cardarine"], "src-b"),
        ],
        policy=POLICY,
        compound_terms=TREN_TERMS,
    )
    assert names == ["cardarine"]


def test_one_source_is_not_enough_to_name_a_substance():
    """The ester promotion rule, applied to the same problem.

    One transcript repeating a mis-heard word is one source having heard it
    wrong once, and a name in this vocabulary can only ever refuse something.
    """
    names = substance_entities(
        [
            entity_fact("E1", "Cardarine raises endurance.", ["cardarine"], "src-a"),
            entity_fact("E2", "It also raises endurance.", ["cardarine"], "src-a"),
        ],
        policy=POLICY,
        compound_terms=TREN_TERMS,
    )
    assert names == []


def test_an_organ_or_an_outcome_is_never_a_substance():
    """The fact extractor labels organs and outcomes beside substances.

    Treating those as names would refuse a route for sitting in the same clause
    as the word `sleep`, which costs real information to catch nothing.
    """
    names = substance_entities(
        [
            entity_fact("E1", "It affects the liver.", ["liver", "sleep", "hair loss"], "src-a"),
            entity_fact("E2", "It affects sleep.", ["liver", "sleep", "hair loss"], "src-b"),
        ],
        policy=POLICY,
        compound_terms=TREN_TERMS,
    )
    assert names == []


def test_a_word_another_vocabulary_already_owns_is_never_a_substance():
    """Markers, routes, forms and classes are written down once, over there."""
    names = substance_entities(
        [
            entity_fact(
                "E1",
                "It raises hematocrit.",
                ["hematocrit", "intramuscular", "anabolic steroid", "bioavailability"],
                "src-a",
            ),
            entity_fact(
                "E2",
                "It raises hematocrit.",
                ["hematocrit", "intramuscular", "anabolic steroid", "bioavailability"],
                "src-b",
            ),
        ],
        policy=POLICY,
        compound_terms=TREN_TERMS,
    )
    assert names == []


def test_the_report_compound_is_never_foreign_to_itself():
    names = substance_entities(
        [
            entity_fact("E1", "Tren is harsh.", ["trenbolone acetate"], "src-a"),
            entity_fact("E2", "Tren is harsh.", ["trenbolone acetate"], "src-b"),
        ],
        policy=POLICY,
        compound_terms=TREN_TERMS,
    )
    assert names == []


def test_a_phrase_is_not_a_name():
    """Two words only when the second is an ester, which is how names are written."""
    evidence = [
        entity_fact(
            f"E{index}",
            "Text.",
            ["muscle protein synthesis", "boldenone undecylenate", "igf"],
            source,
        )
        for index, source in enumerate(("src-a", "src-b"), start=1)
    ]
    names = substance_entities(evidence, policy=POLICY, compound_terms=TREN_TERMS)
    assert names == ["boldenone undecylenate"], "'igf' is too short, the phrase is a phrase"


def test_the_compounds_own_mis_spellings_never_become_foreign_substances():
    """Measured on a live trenbolone run, and it inverted the feature.

    The corpus writes `Trembolone`, `Tremblone` and `tremolone`, atomic facts
    label them as entities, and two distinct sources use each — so all three were
    enrolled as *foreign* substances. The compound's own name, mis-heard, was
    being used to refuse the compound's own material.
    """
    evidence = [
        entity_fact(
            f"E{index}",
            "Text.",
            ["Trembolone", "Tremblone", "tremolone", "Mastron"],
            source,
        )
        for index, source in enumerate(("src-a", "src-b"), start=1)
    ]
    names = substance_entities(
        evidence,
        policy=POLICY,
        compound_terms=TREN_TERMS,
        catalog_names=OTHERS,
    )
    assert names == ["Mastron"], "a mis-spelled Masteron is foreign; a mis-spelled tren is not"


def test_a_catalog_compound_stays_foreign_however_close_it_sits():
    """The exclusion budget is wider than the recovery budget, so this matters.

    `Trestolone` is two edits from `Trenbolone` and is a different drug. It is
    the catalog check, not the arithmetic, that keeps it in the vocabulary.
    """
    evidence = [
        entity_fact(f"E{index}", "Text.", ["Trestolone"], source)
        for index, source in enumerate(("src-a", "src-b"), start=1)
    ]
    assert substance_entities(
        evidence,
        policy=POLICY,
        compound_terms=TREN_TERMS,
        catalog_names=[*OTHERS, "Trestolone"],
    ) == ["Trestolone"]


def test_the_two_edit_budgets_are_different_numbers_on_purpose():
    """Recovery attributes a claim; exclusion only declines to check one.

    Measured across the 459 catalog words of eight characters or more: seven
    pairs are one edit apart and thirty-nine are two apart, every pair being two
    different drugs. Recovery therefore stays at one edit, and exclusion — whose
    failure is a check that does not run — is allowed two.
    """
    from dmm.generation.metadata_grounding import EXCLUSION_EDITS, RECOVERY_EDITS

    assert RECOVERY_EDITS == 1
    assert EXCLUSION_EDITS > RECOVERY_EDITS
    # A two-edit variant is not recovered onto the compound...
    assert not transcription_variant("250 mg of Tremblone", TREN_TERMS, foreign_names=OTHERS)
    # ...but it is still kept out of the foreign vocabulary.
    assert transcription_variant(
        "Tremblone", TREN_TERMS, foreign_names=OTHERS, budget=EXCLUSION_EDITS
    )


def test_a_route_attributed_to_a_non_catalog_substance_is_refused():
    """The gap this closes, end to end through the same check routes already use."""
    span = "cardarine is taken orally in the mornings"
    terms, rejected = validate_term(
        {"route": "oral", "evidence_ids": ["E1"], "supporting_spans": [span]},
        by_label(chunk("E1", span)),
        field="routes",
        vocabulary=POLICY.routes,
        compound_terms=TREN_TERMS,
        foreign_names=[*OTHERS, "cardarine"],
        ester_ids=POLICY.ester_vocabulary,
    )
    assert terms is None
    assert "cardarine" in rejected["reason"]


def test_the_fact_entity_vocabulary_can_be_switched_off():
    """One flag, because this half of the vocabulary is the measured-later half.

    The catalog half is stable. The entity half grows with fact extraction and
    is meant to be re-measured after it, so turning it off has to be one edit.
    """
    from dmm.config import load_config

    shipped = load_config(Path("config/pipeline.yaml"))
    evidence = [
        entity_fact("E1", "Cardarine raises endurance.", ["cardarine"], "src-a"),
        entity_fact("E2", "Cardarine is taken orally.", ["cardarine"], "src-b"),
    ]
    extractor = MetadataExtractor(ScriptedLLM([]), shipped, retriever=StubRetriever(evidence))
    assert "cardarine" in extractor.substance_vocabulary(TREN_TERMS, evidence)

    shipped.data["metadata"]["locality"]["use_fact_entities"] = False
    assert "cardarine" not in extractor.substance_vocabulary(TREN_TERMS, evidence)


# -- transcription variants of the report compound ----------------------------
# The one near-spelling worth recovering, and the only one. Whisper mis-hears the
# compound the report is being generated for; a near-spelling of anything else is
# a different drug and stays unrecognised.
def test_a_mis_transcribed_compound_name_still_owns_its_dose():
    """Measured: `Trembolone` matched nothing and cost a real dose.

    Every other check passed — human, in-span, unit present, unambiguous. The
    span attributed the amount to a substance by name, and the name was this
    compound with one letter wrong.
    """
    evidence = by_label(
        chunk("E1", "Guys were running 250 milligrams of Trembolone per week on that cycle.")
    )
    report, rejected = validate_dose(
        dose(
            "community_report",
            ["E1"],
            ["250 milligrams of Trembolone per week"],
            dose={"value": 250, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
        compound_terms=TREN_TERMS,
        foreign_names=OTHERS,
    )
    assert rejected is None
    assert report.dose.as_dict() == {"value": 250, "unit": "mg"}


def test_a_near_spelling_of_a_different_compound_is_not_recovered():
    """The asymmetry is the whole safety argument.

    A near-spelling of the *target* is worth recovering because the target is
    already known. A near-spelling of anything else is a different drug, and one
    letter is all that separates the two.
    """
    evidence = by_label(
        chunk("E1", "Guys had 250 milligrams of Trestolone per week in the stack as well.")
    )
    report, rejected = validate_dose(
        dose(
            "community_report",
            ["E1"],
            ["250 milligrams of Trestolone per week"],
            dose={"value": 250, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
        compound_terms=TREN_TERMS,
        foreign_names=OTHERS,
    )
    assert report is None
    assert "trestolone" in rejected["reason"].lower()


def test_a_word_the_catalog_records_is_never_a_variant():
    """A drug spelled correctly is not this drug spelled badly.

    `Nandrolone` is two edits from `Trenbolone` and would be refused on distance
    alone. The catalog check is what makes that a rule rather than an arithmetic
    accident, so it is asserted against a name that is one edit away.
    """
    assert transcription_variant("250 mg of Trembolone", TREN_TERMS, foreign_names=OTHERS)
    assert not transcription_variant(
        "250 mg of Trembolone", TREN_TERMS, foreign_names=[*OTHERS, "Trembolone"]
    ), "a catalog compound is spelled correctly, whatever it is close to"


def test_a_short_name_is_never_recovered_by_near_spelling():
    """One letter in a short word is a different word, not a mis-hearing."""
    assert not transcription_variant("he ran tren and eq", ["Tren", "EQ"], foreign_names=OTHERS)


def test_a_transcribed_route_span_is_recovered_the_same_way():
    """Routes and forms use the same locality check, so they get the same fix."""
    terms, rejected = term(
        "intramuscular", ["Trembolone is injected intramuscularly"], field="routes"
    )
    assert rejected is None
    assert [item.id for item in terms] == ["intramuscular"]


def test_one_edit_is_the_whole_budget():
    from dmm.generation.metadata_grounding import within_edits

    assert within_edits("trembolone", "trenbolone"), "one substitution"
    assert within_edits("trenbolon", "trenbolone"), "one deletion"
    assert within_edits("trenbollone", "trenbolone"), "one insertion"
    assert not within_edits("trestolone", "trenbolone"), "two substitutions"
    assert not within_edits("boldenone", "trenbolone")


# -- drug classes -------------------------------------------------------------
# Same machinery as routes and forms, one gate stricter: a class span has to name
# the compound. A class is a definition, sources write it as one, and the phrases
# are exactly the ones a passage uses for the other drugs it discusses.
def drug_class(value: str, spans: list[str], *, drug=TREN_TERMS, others=OTHERS):
    evidence = by_label(chunk("E1", " ... ".join(spans)))
    return validate_term(
        {"drug_class": value, "evidence_ids": ["E1"], "supporting_spans": spans},
        evidence,
        field="drug_classes",
        vocabulary=POLICY.drug_classes,
        compound_terms=drug,
        foreign_names=others,
        ester_ids=POLICY.ester_vocabulary,
        noun="drug_class",
        require_compound_named=True,
    )


def test_a_class_the_passage_states_of_the_compound_is_kept():
    terms, rejected = drug_class(
        "anabolic_androgenic_steroid",
        ["Trenbolone is an extremely potent anabolic steroid"],
    )
    assert rejected is None
    assert [item.id for item in terms] == ["anabolic_androgenic_steroid"]


def test_the_corpus_spelling_of_a_class_resolves_onto_its_id():
    """"anabolic steroid" outnumbers the fully spelled name 544 to 16 in this corpus."""
    terms, rejected = drug_class(
        "anabolic steroid", ["Trenbolone is an anabolic steroid derived from nandrolone"]
    )
    assert rejected is None
    assert [item.id for item in terms] == ["anabolic_androgenic_steroid"]


def test_a_compound_may_belong_to_several_classes():
    first, _ = drug_class(
        "anabolic_androgenic_steroid", ["Trenbolone is a 19-nor anabolic steroid"]
    )
    second, _ = drug_class(
        "nortestosterone_derivative", ["Trenbolone is a 19-nor anabolic steroid"]
    )
    assert [item.id for item in first] == ["anabolic_androgenic_steroid"]
    assert [item.id for item in second] == ["nortestosterone_derivative"]


def test_a_class_of_a_drug_taken_alongside_is_refused():
    """The failure this field is most exposed to, and why its span must name the compound.

    "You will want an aromatase inhibitor" names no compound at all, so the
    fail-open rule that serves routes well would have handed the class to
    whatever compound the report is about. A class is a definition; a definition
    names its subject.
    """
    terms, rejected = drug_class(
        "aromatase_inhibitor", ["Most people run an aromatase inhibitor alongside it"]
    )
    assert terms is None
    assert rejected["field"] == "drug_classes"
    assert "not to this compound" in rejected["reason"]


def test_a_class_the_compound_merely_affects_is_refused():
    terms, rejected = drug_class(
        "gonadotropin", ["It suppresses gonadotropin release within days"]
    )
    assert terms is None
    assert rejected is not None


def test_a_class_the_evidence_does_not_write_is_refused():
    """The vocabulary alone is not evidence; the passage has to say it."""
    terms, rejected = drug_class(
        "sarm", ["Trenbolone is an extremely potent anabolic steroid"]
    )
    assert terms is None
    assert rejected["reason"] == "the term is not in the cited evidence"


def test_a_class_outside_the_vocabulary_is_refused():
    terms, rejected = drug_class(
        "hepatic", ["Trenbolone is hepatic in the sense that it burdens the liver"]
    )
    assert terms is None
    assert rejected["reason"] == "not a known term"


def test_an_evidence_label_where_a_class_was_asked_for_says_so():
    evidence = by_label(chunk("E1", "Metformin is an oral biguanide."))
    terms, rejected = validate_term(
        {"drug_class": "E1", "evidence_ids": ["E1"], "supporting_spans": ["oral biguanide"]},
        evidence,
        field="drug_classes",
        vocabulary=POLICY.drug_classes,
        noun="drug_class",
        require_compound_named=True,
    )
    assert terms is None
    assert rejected["reason"] == "an evidence label was given where a drug_class name was asked for"


def test_a_dose_keeps_its_amount_when_its_route_belongs_to_someone_else():
    """The route drops; the dose does not.

    Dose-level routes are promoted into the top-level list afterwards, so they
    are held to the same standard — but the amount passed its own attribution
    check and losing it would cost more than the route is worth.
    """
    evidence = by_label(
        chunk("E1", "Men run 100 mg per week of it, and testosterone is injected intramuscularly.")
    )
    report, rejected = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["Men run 100 mg per week of it", "testosterone is injected intramuscularly"],
            dose={"value": 100, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
            routes=["intramuscular"],
        ),
        evidence,
        policy=POLICY,
        compound_terms=TREN_TERMS,
        foreign_names=OTHERS,
    )
    assert rejected is None
    assert report.dose.value == 100
    assert report.routes == [], "the route was testosterone's; the dose was not"


def test_the_locality_vocabulary_is_the_compound_catalog():
    """Not a hand-written list of words that are not substances.

    What counts as "some other substance" is a compound this repository already
    has a record of. The compound's own names are filtered out of it, so
    "Trenbolone Acetate" never becomes a reason to refuse trenbolone's routes.
    """
    from dmm.config import load_config

    config = load_config(Path("config/pipeline.yaml"))
    extractor = MetadataExtractor(ScriptedLLM([]), config, retriever=object())

    assert len(extractor.catalog_names) > 100, "the catalog should carry every compound and alias"
    foreign = extractor.foreign_names(["Trenbolone", "Tren", "Trenbolone Acetate", "Parabolan"])
    assert "Testosterone" in foreign
    assert not [name for name in foreign if "renbolone" in name or name == "Tren"]


def test_a_missing_catalog_leaves_the_check_off(config):
    """`catalog/compounds.json` is a build artifact and may not be there yet."""
    extractor = MetadataExtractor(ScriptedLLM([]), config, retriever=object())
    assert extractor.catalog_names == []
    assert extractor.foreign_names(["Trenbolone"]) == []


def test_a_pass_that_forgot_its_envelope_is_still_read():
    """Measured: a dosing pass answered with a bare dose object, not the list.

    That is a real extraction with the wrapper missing. Reading it costs one key
    check; discarding it cost the entire pass, silently, on a live run.
    """
    from dmm.generation.metadata_extractor import entries

    bare = {"context": "performance_use_report", "dose": {"value": 50, "unit": "mg"}}
    assert entries(bare, "reported_dosing") == [bare]
    # An envelope that is present and empty means empty, and must not be read as
    # the entry itself.
    assert entries({"reported_dosing": []}, "reported_dosing") == []
    assert entries({"esters": [], "routes": [], "forms": []}, "esters") == []
    # A single object where a list was asked for is a list of one.
    assert entries({"esters": {"name": "Acetate"}}, "esters") == [{"name": "Acetate"}]


def test_a_known_ester_attribution_survives():
    evidence = by_label(
        chunk("E1", "Men usually run 200 mg per week of the acetate and split the injections.")
    )
    report, _ = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["Men usually run 200 mg per week"],
            dose={"value": 200, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
            ester="acetate",
        ),
        evidence,
        policy=POLICY,
        known_esters={"acetate": "Acetate"},
    )
    assert report.ester == "acetate"


# -- dose contexts -----------------------------------------------------------
PERFORMANCE = (
    "Most guys running this report somewhere between 300 and 500 mg per week, and that "
    "is the range you hear repeated on every forum."
)
COMMUNITY = (
    "The wiki says users on the subreddit commonly report 400 mg per week and describe "
    "it as a slow builder."
)
TRIAL = (
    "In the trial, participants received 200 mg per week for twelve weeks under "
    "supervision, and compliance was recorded weekly."
)
ANIMAL = (
    "In the toxicology work the rats received 5 mg/kg/day for twelve weeks before the "
    "kidneys were examined."
)


def dose(context: str, ids: list[str], spans: list[str], **extra) -> dict:
    return {"context": context, "evidence_ids": ids, "supporting_spans": spans, **extra}


def test_a_performance_use_report_keeps_its_context_and_its_range():
    evidence = by_label(chunk("E1", PERFORMANCE))
    report, rejected = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["between 300 and 500 mg per week"],
            dose={"min": 300, "max": 500, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.context == "performance_use_report"
    assert report.dose.as_dict() == {"min": 300, "max": 500, "unit": "mg"}


def test_a_community_account_is_a_community_report():
    evidence = by_label(chunk("E1", COMMUNITY))
    report, rejected = validate_dose(
        dose(
            "community_report",
            ["E1"],
            ["users on the subreddit commonly report 400 mg per week"],
            dose={"value": 400, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.context == "community_report"


def test_a_clinical_trial_dose_is_not_relabelled_as_performance_use():
    evidence = by_label(chunk("E1", TRIAL))
    report, rejected = validate_dose(
        dose(
            "clinical_trial",
            ["E1"],
            ["participants received 200 mg per week"],
            dose={"value": 200, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
            duration={"value": 12, "unit": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.context == "clinical_trial"
    assert report.duration.as_dict() == {"value": 12, "unit": "week"}


def test_the_eight_contexts_are_the_only_ones_there_are():
    """A ninth value would fall through every consumer's switch silently."""
    assert DOSE_CONTEXTS == (
        "approved_human",
        "off_label_human",
        "clinical_trial",
        "case_report",
        "observational",
        "performance_use_report",
        "community_report",
        "author_opinion",
    )
    for forbidden in ("veterinary", "animal_study", "animal_experiment", "animal"):
        assert forbidden not in DOSE_CONTEXTS


def test_an_unknown_context_is_rejected_rather_than_coerced():
    evidence = by_label(chunk("E1", PERFORMANCE))
    report, rejected = validate_dose(
        dose(
            "veterinary",
            ["E1"],
            ["between 300 and 500 mg per week"],
            dose={"min": 300, "max": 500, "unit": "mg"},
        ),
        evidence,
        policy=POLICY,
    )
    assert report is None
    assert "allowed values" in rejected["reason"]


# -- the animal rule ---------------------------------------------------------
def test_an_animal_dose_never_becomes_a_reported_human_dose():
    evidence = by_label(chunk("E1", ANIMAL))
    report, rejected = validate_dose(
        dose(
            "observational",
            ["E1"],
            ["the rats received 5 mg/kg/day"],
            dose={"value": 5, "unit": "mg/kg"},
        ),
        evidence,
        policy=POLICY,
    )
    assert report is None
    assert "animal" in rejected["reason"]


def test_an_animal_per_kg_dose_is_refused_even_when_the_span_hides_the_animal():
    """The animal gate widens for a per-body-weight dose.

    `mg/kg` is how nearly every animal dose is written. It used to be refused on
    that basis alone — which also threw away true human figures, so the unit ban
    is gone and this gate carries the weight instead: for a per-kg dose an animal
    term anywhere in the cited evidence is disqualifying, not just one in the
    quoted span. Here the span says only "received 5 mg/kg/day"; the passage it
    came from is about rats, one word before the span itself — near enough that
    this is also caught by the near-span check alone, so "supporting span" is
    the accurate reason even though the quoted candidate string omits "rats".
    """
    evidence = by_label(chunk("E1", ANIMAL + " The men in the follow-up study were unaffected."))
    report, rejected = validate_dose(
        dose(
            "observational",
            ["E1"],
            ["received 5 mg/kg/day for twelve weeks"],
            dose={"value": 5, "unit": "mg/kg"},
        ),
        evidence,
        policy=POLICY,
    )
    assert report is None
    assert "supporting span describes animal dosing" in rejected["reason"]


def test_a_weight_based_dose_is_refused_by_a_distant_animal_word_too():
    """The far half of the per-kg widening, with the animal word genuinely far.

    Unlike the case above, "rats" sits well outside `PROXIMITY_WINDOW` here —
    several sentences from the dose — so this is the only case that actually
    exercises `animal_far` for a weight-based dose rather than `animal_near`
    catching it first. A per-kg dose still has to be refused: the near/far
    split only ever changes which text an absolute dose's human check reads,
    never whether a per-kg dose is checked against the whole passage.
    """
    evidence = by_label(
        chunk(
            "E1",
            "The rats were housed individually and monitored daily by the research team "
            "throughout the full duration of the trial, with body weight and food intake "
            "recorded every single morning without exception. Doses were kept consistent "
            "throughout at 5 mg/kg/day, unchanged for twelve weeks.",
        )
    )
    report, rejected = validate_dose(
        dose(
            "observational",
            ["E1"],
            ["5 mg/kg/day, unchanged for twelve weeks"],
            dose={"value": 5, "unit": "mg/kg"},
        ),
        evidence,
        policy=POLICY,
    )
    assert report is None
    assert "cited evidence describes animal dosing" in rejected["reason"]


def test_a_human_per_body_weight_dose_is_reported_rather_than_discarded():
    """Refusing to represent this was refusing to report what a source said.

    "Half a milligram per one pound of body weight" is a real prescription and
    "5 mg/kg/day in the trial" is a real trial dose. The unit is kept exactly as
    written — pounds are not converted to kilograms — and `basis` says out loud
    that the figure needs a body mass before it is a dose, so nothing downstream
    can add it to an absolute one by accident.
    """
    evidence = by_label(
        chunk("E1", "Patients received 5 mg/kg/day for twelve weeks in the published trial.")
    )
    report, rejected = validate_dose(
        dose(
            "clinical_trial",
            ["E1"],
            ["Patients received 5 mg/kg/day"],
            dose={"value": 5, "unit": "mg/kg"},
            frequency={"count": 1, "period": "day"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    rendered = report.as_frontmatter()
    assert rendered["dose"] == {"value": 5, "unit": "mg/kg", "basis": "body_weight"}
    # The weekly figure is arithmetic the frequency supports, and it stays
    # per-kilogram: resolving the weight would need a body mass nobody stated.
    assert rendered["normalized"]["amount_per_week"] == {
        "value": 35, "unit": "mg/kg/week", "basis": "body_weight", "derived": True
    }


def test_pounds_are_not_converted_to_kilograms():
    evidence = by_label(
        chunk(
            "E1",
            "The prescribing information for people gives 0.5 milligrams per pound of body "
            "weight, and patients were dosed on that basis.",
        )
    )
    report, rejected = validate_dose(
        dose(
            "approved_human",
            ["E1"],
            ["0.5 milligrams per pound of body weight"],
            dose={"value": 0.5, "unit": "mg/lb"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.dose.as_dict() == {"value": 0.5, "unit": "mg/lb", "basis": "body_weight"}
    assert report.normalized is None, "no frequency was stated, so nothing is derived"


def test_a_figure_the_source_spelled_as_a_fraction_is_read_as_one():
    """"Half a milligram" grounds `0.5`, and the danger that used to forbid it is
    measured rather than assumed.

    This was refused on the grounds that a corpus saying "half-life" on nearly
    every page would make 0.5 groundable almost anywhere — true of a naive
    `half -> 0.5`, and the reason the fraction went unread. The rule is anchored
    to the article instead, and over the whole corpus that separates the senses
    cleanly: of 3,800 "half"s, 1,293 are "half-life" and not one of them composes
    to a number, 2,052 are bare prose ("about half that of testosterone") and
    stay prose, and the 455 written "half a/an" are the fractions.

    It matters because the figure is real: the veterinary span that carries
    equipoise's horse dose reads "half a milligram per one pound".
    """
    evidence = by_label(
        chunk("E1", "Patients were given half a milligram per pound of body weight each day.")
    )
    report, rejected = validate_dose(
        dose(
            "approved_human",
            ["E1"],
            ["half a milligram per pound of body weight"],
            dose={"value": 0.5, "unit": "mg/lb"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.dose.as_dict() == {
        "value": 0.5,
        "unit": "mg/lb",
        "basis": "body_weight",
    }


def test_a_half_life_is_not_a_figure_of_one_half():
    """The 1,293 occurrences the rule above must never touch."""
    assert with_number_words("the half life being twenty to thirty minutes") == (
        "the half life being 20 to 30 minutes"
    )
    assert with_number_words("half-life of only two minutes") == "half-life of only 2 minutes"
    assert "0.5" not in with_number_words("its terminal half-life")
    # Nor the bare comparative, which is the larger share of the word's uses.
    assert "0.5" not in with_number_words("about half that of testosterone")
    assert "0.5" not in with_number_words("cut it in half")


def test_the_two_shapes_a_fraction_is_written_in():
    """"four and a half hours" (890 here) and "half a cc" (186)."""
    assert with_number_words("metabolized within four to four and a half hours") == (
        "metabolized within 4 to 4.5 hours"
    )
    assert with_number_words("two and a half IUs") == "2.5 ius"
    assert with_number_words("half an hour") == "0.5 hour"
    assert numeric_values("two and a half IUs") == {"2.5"}
    # The composition rules above still hold either side of a fraction.
    assert with_number_words("a hundred and twenty milligrams") == "120 milligrams"
    assert with_number_words("ten twelve reps") == "10 12 reps"


def test_a_unit_written_against_its_number_is_still_the_unit():
    """"20mg" is the majority spelling here, and it was failing the unit check.

    Measured on the corpus: 3,304 doses write the unit glued to the number
    against 2,222 that space it. The left word boundary rejected a preceding
    digit, so a dose could be refused for a unit its evidence stated plainly.
    The right boundary is unchanged, which is what still keeps "mg" out of
    "mgcl", and a digit-initial needle is unchanged, which keeps "20" out of
    "120".
    """
    assert term_in("mg", "I ran 20mg ED")
    assert term_in("iu", "250iu daily")
    assert not term_in("mg", "5mgcl of it")
    assert not term_in("20", "120 mg per week")
    assert not term_in("rat", "hydrated tissue")


def test_the_dosing_shorthand_is_read_as_a_schedule():
    """This corpus writes the code far more often than it writes the words.

    Measured: ED 281 times, EOD 208, E3D 102, E3.5D 72, and a tail of
    E2D/E4D/E5D/E7D at 37. Only EOD was understood, so roughly 490 stated
    schedules were reaching the reader as an amount with no schedule at all.
    """
    assert frequency_from_span("20mg ED") == Frequency(count=1, period="day")
    assert frequency_from_span("600mg E3D") == Frequency(every=3, unit="day")
    assert frequency_from_span("300 mg E7D") == Frequency(count=1, period="week")


def test_a_half_day_interval_is_read_as_the_weekly_count_it_names():
    """E3.5D is exactly twice a week, and `every` holds whole days only.

    Rounding it to "every 3 days" would publish a weekly figure 14% too high
    while looking every bit as grounded as a true one, so an interval that
    cannot be represented exactly is left unread instead.
    """
    assert frequency_from_span("250 mg E3.5D") == Frequency(count=2, period="week")
    assert frequency_from_span("250 mg E4.5D") is None


def test_the_daily_code_is_only_read_against_a_quantity():
    """"ED" is also erectile dysfunction, and this corpus discusses both.

    Of 417 bare "ED"s in the corpus 238 sit against a number and 9 mean the
    condition — and not one of the 9 does both, so adjacency to a quantity
    separates them cleanly.
    """
    assert frequency_from_span("he has ED and low libido") is None
    assert frequency_from_span("50mcg/ED") == Frequency(count=1, period="day")


def test_two_different_codes_in_one_span_determine_neither():
    """Same rule as every other reading here: ambiguity yields nothing."""
    assert frequency_from_span("250mg E3.5D and 100mg E3D") is None


def test_a_digit_in_a_compound_name_is_not_a_figure():
    """A quarter of the catalog is named with a digit: 110 of 434 compounds.

    "the half-life of t3 is anywhere between 10 to 22 hours" read as {10-22, 3},
    and `_quantity_from_spans` refuses a span that states two figures — so
    liothyronine published no half-life at all, from a sentence that states one
    plainly. The identical sentence with the name written out read correctly,
    which is how this was found.
    """
    assert numeric_values("the half-life of t3 is anywhere between 10 to 22 hours") == {"10", "22"}
    assert number_expressions("the half-life of t3 is between 10 to 22 hours") == {("10", "22")}

    # Both letter shapes, and the whole run rather than its first digit: without
    # that, "b12" still yielded 2 and "mk-677" still yielded 77.
    assert numeric_values("B12 injections of 1000 mcg") == {"1000"}
    assert numeric_values("MK-677 at 25mg before bed") == {"25"}
    assert numeric_values("LGD-4033 20mg") == {"20"}
    assert numeric_values("IGF-1 rose to 250") == {"250"}
    assert numeric_values("T3/T4 levels") == set()

    # Figures that merely sit near letters are untouched.
    assert numeric_values("20mg twice a day") == {"20"}
    assert numeric_values("a 5-day break") == {"5"}
    assert numeric_values("Weeks 1-16 at 200-250 mg") == {"1", "16", "200", "250"}
    assert numeric_values("1,200 mg total") == {"1200"}
    assert numeric_values("free T3 was 2.53 picograms") == {"2.53"}


def test_a_marker_is_listed_once_however_many_passages_grade_it():
    """`relevance` is an annotation on a marker, not part of which marker it is.

    Keying merge on it published `tsh` twice on the liothyronine report — graded
    "high" from one pair of passages and ungraded from another — which reads to a
    consumer as two separate things to watch.
    """
    from dmm.generation.metadata import MonitoringMarker, merge_entries

    def marker(name, relevance=""):
        return MonitoringMarker(marker=name, category="endocrine", relevance=relevance)

    merged = merge_entries([marker("tsh", "high"), marker("tsh")])
    assert [(m.marker, m.relevance) for m in merged] == [("tsh", "high")]

    merged = merge_entries([marker("tsh"), marker("tsh", "high")])
    assert [(m.marker, m.relevance) for m in merged] == [("tsh", "high")]

    # Two passages that contradict each other have established no relevance
    # between them, and publishing the first to arrive would pass one source's
    # judgement off as the corpus's.
    merged = merge_entries([marker("tsh", "high"), marker("tsh", "low")])
    assert [(m.marker, m.relevance) for m in merged] == [("tsh", "")]

    # Different markers stay different.
    merged = merge_entries([marker("tsh", "high"), marker("free_t3", "high")])
    assert {m.marker for m in merged} == {"tsh", "free_t3"}


def test_the_thyroid_panel_is_a_marker_family():
    """`tsh` was the only thyroid marker, so a thyroid drug reported none.

    The corpus states free T3 137 times, free T4 99, total T3 53 and total T4 37,
    and the liothyronine run published an empty `monitoring` array — with no
    rejection to show for it, because a marker absent from the vocabulary is
    never proposed in the first place. An empty field and nothing to report look
    identical from the outside.

    There is deliberately no bare `t3` marker: on this compound the bare name is
    the drug, and "25 micrograms T3" is a dose. Nobody takes a dose of *free* T3,
    so the qualified names carry the reading without that collision.
    """
    assert {"free_t3", "free_t4", "total_t3", "total_t4"} <= set(POLICY.markers)
    assert "t3" not in POLICY.markers and "t4" not in POLICY.markers
    for marker in ("free_t3", "free_t4", "total_t3", "total_t4"):
        assert POLICY.marker_categories[marker] == "endocrine"

    evidence = by_label(
        chunk("E1", "On T3 my free T3 was 2.53 picograms per millilitre, so watch free T3.")
    )
    markers, rejected = validate_marker(
        {"marker": "free_t3", "evidence_ids": ["E1"],
         "supporting_spans": ["my free T3 was 2.53 picograms per millilitre"]},
        evidence, policy=POLICY,
    )
    assert rejected is None
    assert [m.marker for m in markers] == ["free_t3"]


def test_the_unit_written_with_its_periods_is_the_same_unit():
    """"2.5 i.u.'s" is how this corpus writes a growth hormone dose.

    `normalize` cannot simply drop periods, because a decimal point has to
    survive and "2.5" must not become "25", so a letters-and-periods run is
    collapsed on its own. Four of the growth hormone run's fourteen refusals were
    doses refused for a unit written in every one of their spans.
    """
    assert term_in("iu", "2.5 i.u.'s")
    assert term_in("iu", "Week 6: HGH 3 i.u.'s split into two injections")
    assert term_in("iu", "5000 I.U.")
    assert term_in("im", "given i.m. weekly")

    # Every element is a single letter, which is what keeps a domain out: a
    # looser rule collapsed "i.imgur.com" to "iimgurcom".
    assert "i.imgur.com" in normalize("posted at https://i.imgur.com/abc")

    # The things a period still separates.
    assert numeric_values("take 2.5 mg") == {"2.5"}
    assert not term_in("dit", "vitamin d. it also helps")


def test_units_is_a_spelling_of_iu_but_not_the_one_a_lab_uses():
    """Both senses are here and the lab sense is the larger one.

    "eight units per day" and "six units of growth hormone" are doses — six of
    the growth hormone run's refusals were exactly this — while "the ALT ended up
    around 100 units per liter" is a concentration. There are 339 of the latter
    against roughly 74 of the former, so admitting the spelling without excluding
    the denominator would buy a fix for a missed grounding with a false one.
    """
    spellings = ["iu", "ius", "unit", "units"]
    assert amounts_in("The dose sometimes reached eight units per day.", "IU", spellings) == {"8"}
    assert amounts_in("eight units of growth and 50 units of insulin", "IU", spellings) == {
        "8",
        "50",
    }
    assert amounts_in("the alt and the ast end up at around 100 units per liter", "IU",
                      spellings) == set()
    assert amounts_in("CPK used to be 2,000, 3,000, 5,000 units per liter", "IU",
                      spellings) == set()


def test_a_hyphen_binds_a_figure_to_its_unit():
    """"a 36-unit Humatrope", "a 200-mg dose" — 134 of them in this corpus."""
    assert amounts_in("he did a whole bottle, 36-unit Humatrope", "IU", ["unit", "units"]) == {"36"}
    assert amounts_in("a 200-mg dose", "mg", ["mg"]) == {"200"}
    # The unit still has to follow immediately, so a range cannot merge.
    assert amounts_in("between 20-30 mg per day", "mg", ["mg"]) == {"30"}


def test_a_count_above_one_has_to_have_been_written():
    """The mirror of the reading bug, in the checking direction.

    `frequency_terms` emitted the shared base spellings — "per week", "a week" —
    for every count, so an extractor's `{count: 3, period: week}` grounded itself
    on a span reading "150 mg per week" and published 450 mg/week: three times
    the figure the source states. The base spellings stay for count 1 alone,
    where "300 mg per week" really does say it.
    """
    evidence = by_label(chunk("E1", "Suggested maximum dose is 150 mg per week for most."))
    entry = lambda freq: dose(  # noqa: E731
        "performance_use_report", ["E1"], ["150 mg per week"],
        dose={"value": 150, "unit": "mg"}, frequency=freq,
    )
    report, rejected = validate_dose(entry({"count": 3, "period": "week"}), evidence, policy=POLICY)
    assert rejected is None
    assert report.normalized is None, "a count nobody wrote derives no weekly figure"

    report, rejected = validate_dose(entry({"count": 1, "period": "week"}), evidence, policy=POLICY)
    assert report.normalized.as_dict() == {"value": 150, "unit": "mg/week"}

    # And a count the span does write still grounds, in words or in digits.
    for text, freq, weekly in [
        ("I take 150 mg three times per week", {"count": 3, "period": "week"}, 450),
        ("I take 150 mg twice daily", {"count": 2, "period": "day"}, 2100),
        ("I run 150 mg five times per week", {"count": 5, "period": "week"}, 750),
    ]:
        written = by_label(chunk("E1", text + "."))
        report, rejected = validate_dose(
            dose("performance_use_report", ["E1"], [text],
                 dose={"value": 150, "unit": "mg"}, frequency=freq),
            written, policy=POLICY,
        )
        assert rejected is None
        assert report.normalized.as_dict() == {"value": weekly, "unit": "mg/week"}, text


def test_a_stated_count_is_read_rather_than_looked_up_in_a_spelling_table():
    """The counted schedules were enumerated spelling by spelling, and the
    enumeration was missing the corner this corpus uses most.

    "3 times per week" and "three times a week" were both in the table; "three
    times per week" was not, and it appears 526 times against the 76 of the
    spelling that worked. A miss fell through to the generic table, which answers
    *once* — so "200 mg three times per week" published 200 mg/week behind a
    quotation that says 600. Measured across the corpus, about 1,538 stated
    schedules read as once against 226 read correctly, every error understating
    the weekly figure by the count.
    """
    for span, count, period in [
        ("three times per week", 3, "week"),
        ("twice per day", 2, "day"),
        ("twice per week", 2, "week"),
        ("three times per day", 3, "day"),
        ("five times per week", 5, "week"),
        ("four times per week", 4, "week"),
        ("seven times per week", 7, "week"),
        ("three times weekly", 3, "week"),
        ("twice daily", 2, "day"),
        ("3x/week", 3, "week"),
        ("2x per week", 2, "week"),
    ]:
        assert frequency_from_span(span) == Frequency(count=count, period=period), span

    # The spellings the table did hold still read the same way.
    assert frequency_from_span("three times a week") == Frequency(count=3, period="week")
    assert frequency_from_span("twice a day") == Frequency(count=2, period="day")
    assert frequency_from_span("once a week") == Frequency(count=1, period="week")


def test_a_schedule_that_cannot_be_read_is_refused_not_answered_once():
    """Falling through to the generic table is what made this a false grounding.

    "five days per week" is a training split in 53 of the 111 places that
    spelling appears here, so a count is deliberately not read off `days` — but
    reading nothing must not mean answering "once a week", which is a figure the
    source contradicts rather than merely one it does not state.
    """
    assert frequency_from_span("six days a week") is None
    assert frequency_from_span("inject five days per week") is None


def test_a_count_is_only_read_off_a_dosing_noun():
    """"200 grams per day" is not a schedule, and 73 such phrases are here."""
    assert frequency_from_span("200 grams per day") == Frequency(count=1, period="day")
    assert frequency_from_span("I drink 3 liters a day") == Frequency(count=1, period="day")
    assert frequency_from_span("2 iu daily") == Frequency(count=1, period="day")
    assert frequency_from_span("run it for 12 weeks") is None


def test_a_count_written_as_a_range_is_left_unread():
    """`Frequency` holds one count, and every available answer is wrong.

    The generic table used to answer *once* for "two to three times daily",
    which is outside the stated range altogether; taking the upper bound
    publishes three where the source said two to three. Same rule as E4.5D: a
    schedule that cannot be represented exactly is left unread rather than
    rounded to whichever end flatters it. There are 114 of these here.
    """
    assert frequency_from_span("Dosage: 500 mg two to three times daily") is None
    assert frequency_from_span("three to five times weekly") is None
    assert frequency_from_span("two or three times per week") is None
    assert frequency_from_span("3-5 times per week") is None
    # The word range carries no counting noun to identify it by, so the noun is
    # required of a digit range and optional of a word one.
    assert frequency_from_span("three milligrams once or twice per day") is None

    # A range of *amounts* is not a range of counts and still reads its schedule.
    assert frequency_from_span("20-30 mg per day") == Frequency(count=1, period="day")
    assert frequency_from_span("20-30/day") == Frequency(count=1, period="day")
    assert frequency_from_span("1-2 units/day") == Frequency(count=1, period="day")


def test_a_generic_period_the_count_does_not_cover_is_a_second_schedule():
    """A counted schedule beats a generic one only on the same period.

    "twice a day" contains "a day" and is one statement read twice; "three times
    per week ... per day" is two statements, and the generic match is the
    evidence of the second one.
    """
    assert frequency_from_span("50 mg twice a day") == Frequency(count=2, period="day")
    assert frequency_from_span("50 mg three times per week and 25 mg per day") is None
    assert frequency_from_span("250-500 iu 3x/week or EOD") is None


def test_a_dose_taken_three_times_a_week_publishes_three_times_the_weekly_figure():
    """End to end, on the spelling that used to publish a third of the truth."""
    evidence = by_label(
        chunk("E1", "For HCG I run 250 iu three times per week alongside the test.")
    )
    report, rejected = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["I run 250 iu three times per week"],
            dose={"value": 250, "unit": "IU"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.frequency.as_dict() == {"count": 3, "period": "week"}
    assert report.normalized.as_dict() == {"value": 750, "unit": "IU/week"}


def test_a_dose_written_in_shorthand_publishes_its_weekly_figure():
    """End to end, on the wording the corpus actually uses."""
    evidence = by_label(chunk("E1", "For the first six weeks I ran 20mg ED and felt fine."))
    report, rejected = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["I ran 20mg ED"],
            dose={"value": 20, "unit": "mg"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.frequency.as_dict() == {"count": 1, "period": "day"}
    assert report.normalized.as_dict() == {"value": 140, "unit": "mg/week"}


def test_a_value_beside_one_bound_becomes_a_range():
    """FORMAT.md: exactly one shape, either `value` or `min` and `max`.

    Models write `{"value": 40, "max": 60}` for "started at 40 micrograms, the
    dose was increased to 60" — an escalation, which as a reported figure is a
    range. Both keys were published together, which the format forbids and which
    left a consumer reading `value` seeing 40 where the source said 40 to 60.
    Four of twenty-five published reports carried the malformed shape.
    """
    quantity = read_quantity({"unit": "mcg", "value": 40, "max": 60}, units=["mcg"])
    assert quantity.as_dict() == {"min": 40, "max": 60, "unit": "mcg"}

    quantity = read_quantity({"unit": "mcg", "value": 80, "min": 20}, units=["mcg"])
    assert quantity.as_dict() == {"min": 20, "max": 80, "unit": "mcg"}


def test_a_value_above_its_own_maximum_is_ordered_not_published():
    """`{"value": 120, "max": 80}` published exactly that, ends out of order."""
    quantity = read_quantity({"unit": "mcg", "value": 120, "max": 80}, units=["mcg"])
    assert quantity.as_dict() == {"min": 80, "max": 120, "unit": "mcg"}


def test_a_bound_equal_to_the_value_is_one_figure():
    """`{"value": 280, "max": 280}` is 280, not a range from 280 to 280."""
    quantity = read_quantity({"unit": "mg", "value": 280, "max": 280}, units=["mg"])
    assert quantity.as_dict() == {"value": 280, "unit": "mg"}


def test_a_spoken_numeral_grounds_the_number_it_names_and_not_its_parts():
    """The bug this guards is a false grounding, not a missed one.

    Number words were substituted one at a time, so "two hundred micrograms"
    became "2 100 micrograms". Callers look for a number written directly
    against the unit, so that span went on to *ground a claim of 100
    micrograms* — a figure no source stated, at half the dose one did. Found on
    the clenbuterol corpus, where "sixty to higher then two hundred micrograms"
    is how a real passage words it.
    """
    assert with_number_words("two hundred micrograms") == "200 micrograms"
    assert with_number_words("twenty five milligrams") == "25 milligrams"
    assert with_number_words("one hundred and twenty micrograms") == "120 micrograms"
    assert with_number_words("a thousand pound horse") == "1000 pound horse"
    assert numeric_values("two hundred micrograms") == {"200"}


def test_a_grouped_number_is_one_number():
    """The comma in "1,200" is part of the number, not punctuation around it.

    Stripping it to a space made "1,200 mg" read as "1 200 mg", which grounded a
    claim of 200 mg against a source that said 1,200 — and "a 1,000 mg dose"
    grounded 0 mg. The corpus writes 2,044 numbers with digit grouping.
    """
    assert with_number_words("1,200 milligrams") == "1200 milligrams"
    assert numeric_values("a 1,000 mg dose") == {"1000"}
    assert numeric_values("10,000 iu") == {"10000"}


def test_a_comma_that_is_not_digit_grouping_still_separates():
    """Only an exact group of three is grouping; a date is two numbers."""
    assert numeric_values("January 1, 2024") == {"1", "2024"}
    assert numeric_values("1,2 mg") == {"1", "2"}


def test_two_numbers_side_by_side_stay_two_numbers():
    """Composition has to be conservative, because adjacency is not addition.

    A spoken range is written as two numerals with nothing between them, so
    joining every neighbouring pair would turn "twenty thirty" into fifty — a
    dose no one mentioned, invented by the reader. Only the shapes English uses
    for a single quantity compose: tens-then-unit, and anything a scale word
    multiplies or continues.
    """
    assert with_number_words("twenty thirty mg") == "20 30 mg"
    assert with_number_words("ten to twelve reps") == "10 to 12 reps"
    assert with_number_words("five ten fifteen") == "5 10 15"
    assert with_number_words("one milligram per one pound") == "1 milligram per 1 pound"


def test_a_hyphenated_numeral_is_one_number():
    """Transcripts spell it both ways and it is the same figure either way."""
    assert with_number_words("twenty-five mg") == "25 mg"


def test_a_dose_spelled_out_in_words_is_grounded_at_its_real_value():
    """End to end: the passage that exposed this, refused before and after.

    Before the fix the span offered 100 and this proposal of 200 was refused as
    ungrounded. The fix does not merely admit it — it admits it *because* the
    span really says 200, and a proposal of 100 against the same span is now
    correctly refused instead.
    """
    evidence = by_label(
        chunk("E1", "Doses ranging from sixty to higher then two hundred micrograms are common.")
    )
    report, rejected = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["ranging from sixty to higher then two hundred micrograms"],
            dose={"min": 60, "max": 200, "unit": "mcg"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.dose.as_dict() == {"min": 60, "max": 200, "unit": "mcg"}

    _, refused = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["ranging from sixty to higher then two hundred micrograms"],
            dose={"min": 60, "max": 100, "unit": "mcg"},
        ),
        evidence,
        policy=POLICY,
    )
    assert refused["reason"] == "numbers not in the quoted span: 100"


def test_an_absolute_dose_carries_no_basis():
    """`basis` is present only when it means something, so a consumer can branch."""
    evidence = by_label(chunk("E1", PERFORMANCE))
    report, _ = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["between 300 and 500 mg per week"],
            dose={"min": 300, "max": 500, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert "basis" not in report.as_frontmatter()["dose"]
    assert report.dose.weight_based is False


def test_a_dose_that_names_no_species_is_a_human_dose():
    """Silence about the species is not evidence of a horse.

    There used to be a gate here requiring a word like "men" or "patients"
    somewhere in the evidence. It was refusing this corpus's most characteristic
    dosing material — a cycle template names no human, and nobody writes one for
    a horse. Measured across three compounds, two of them veterinary drugs, it
    cost nine distinct human performance doses and caught nothing veterinary.
    """
    evidence = by_label(
        chunk("E1", "The compound was administered at 40 mg per day throughout the period.")
    )
    report, rejected = validate_dose(
        dose(
            "observational",
            ["E1"],
            ["administered at 40 mg per day"],
            dose={"value": 40, "unit": "mg"},
            frequency={"count": 1, "period": "day"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.dose.as_dict() == {"value": 40, "unit": "mg"}


def test_a_schedule_written_only_in_the_span_still_derives_a_weekly_figure():
    """Measured: ten equipoise doses published with no `normalized` figure.

    The extractor put the schedule in neither the `frequency` field nor the unit
    — it was sitting in the quotation the whole time, as "/ week".
    """
    from dmm.generation.metadata_grounding import frequency_from_span

    assert frequency_from_span("Dosage: 50-75 mg / week").as_dict() == {
        "count": 1,
        "period": "week",
    }
    # A specific schedule beats a generic one: "twice a day" contains "a day".
    assert frequency_from_span("50 mg twice a day").as_dict() == {"count": 2, "period": "day"}
    # A duration is not a schedule, and two schedules determine neither.
    assert frequency_from_span("300 mg for one week") is None
    assert frequency_from_span("50 mg three times per week and 25 milligrams per day") is None

    evidence = by_label(
        chunk("E1", "Suggested maximum dose is 150 mg / week for most people running it.")
    )
    report, rejected = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["Suggested maximum dose is 150 mg / week"],
            dose={"value": 150, "unit": "mg"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.frequency.as_dict() == {"count": 1, "period": "week"}
    assert report.normalized.as_dict() == {"value": 150, "unit": "mg/week"}


def test_a_cycle_template_is_a_human_dose():
    """The measured case: 12 of equipoise's 12 doses were being refused."""
    evidence = by_label(
        chunk(
            "E1",
            "* Weeks 1-20: Testosterone Enanthate, 250 mg, E3.5D (500mg per week) "
            "* Weeks 1-16: Equipoise, 200-250 mg, E3.5D (400-500mg per week)",
        )
    )
    report, rejected = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["Weeks 1-16: Equipoise, 200-250 mg"],
            dose={"min": 200, "max": 250, "unit": "mg"},
        ),
        evidence,
        policy=POLICY,
        compound_terms=["Equipoise", "Boldenone"],
        foreign_names=OTHERS,
    )
    assert rejected is None
    assert report.dose.as_dict() == {"min": 200, "max": 250, "unit": "mg"}


def test_an_absolute_dose_beside_animal_wording_and_nothing_human_is_refused():
    """The backstop that replaced the gate.

    An animal word near the span always refuses. Here "animals" sits just
    outside the model's own quoted candidate string but well inside
    `PROXIMITY_WINDOW`, so this is caught by the near check -- the same
    outcome the old "in the quoted span" rule reached by a cruder measure of
    "nearby".
    """
    evidence = by_label(
        chunk(
            "E1",
            "Each group was dosed at 40 mg per day for twelve weeks. The animals were "
            "weighed weekly throughout.",
        )
    )
    report, rejected = validate_dose(
        dose(
            "clinical_trial",
            ["E1"],
            ["dosed at 40 mg per day"],
            dose={"value": 40, "unit": "mg"},
        ),
        evidence,
        policy=POLICY,
    )
    assert report is None
    assert "supporting span describes animal dosing" in rejected["reason"]


def test_a_distant_animal_word_refuses_an_absolute_dose_with_nothing_human_near():
    """The genuinely far half of the backstop: no animal word near the dose,
    none of `human_terms` near it either, but the passage is still about
    animals a couple of sentences away. Refused via `animal_far`, not
    `animal_near` -- the case `PROXIMITY_WINDOW` on its own cannot catch.
    """
    evidence = by_label(
        chunk(
            "E1",
            "Doses were kept consistent throughout at 40 mg per day for twelve weeks, with "
            "no deviation permitted under the study protocol for any reason whatsoever. "
            "The animals were weighed and examined by the veterinary staff every morning.",
        )
    )
    report, rejected = validate_dose(
        dose(
            "clinical_trial",
            ["E1"],
            ["40 mg per day for twelve weeks"],
            dose={"value": 40, "unit": "mg"},
        ),
        evidence,
        policy=POLICY,
    )
    assert report is None
    assert "cited evidence describes animal dosing" in rejected["reason"]


def test_a_passing_mention_of_animals_does_not_refuse_a_human_recommendation():
    """Measured, and the reason the backstop is conditional rather than flat.

    "animal" sits in the same 1,400-character chunk as a plainly human
    recommendation. Refusing the recommendation for the passing mention is the
    false rejection this feature spends real information on.
    """
    evidence = by_label(
        chunk(
            "E1",
            "I would recommend everybody to start a little bit lower at maybe 250 to 300 "
            "milligrams per week and assess your tolerance, because boldenone has been "
            "looked at in animal work as well.",
        )
    )
    report, rejected = validate_dose(
        dose(
            "author_opinion",
            ["E1"],
            ["start a little bit lower at maybe 250 to 300 milligrams per week"],
            dose={"min": 250, "max": 300, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.dose.as_dict() == {"min": 250, "max": 300, "unit": "mg"}


def test_a_distant_filler_word_does_not_rescue_a_nearby_animal_word():
    """The loophole this proximity check exists to close.

    Checked against `human_terms` anywhere in the cited evidence rather than
    near the dose, this used to be accepted: "You" — ordinary second-person
    address, present in nearly every transcript regardless of topic — sits
    far from the dose in an unrelated closing sentence, while "animals" sits
    right beside it. A rat study's own dose must not publish as a human one
    because the passage happens to address a listener somewhere else in it.
    """
    evidence = by_label(
        chunk(
            "E1",
            "Each group was dosed at 40 mg per day for twelve weeks. The animals were "
            "weighed weekly throughout. You can see the full protocol in the appendix.",
        )
    )
    report, rejected = validate_dose(
        dose(
            "clinical_trial",
            ["E1"],
            ["dosed at 40 mg per day"],
            dose={"value": 40, "unit": "mg"},
        ),
        evidence,
        policy=POLICY,
    )
    assert report is None
    assert "describes animal dosing" in rejected["reason"]


def test_the_span_itself_naming_an_animal_still_refuses_whatever_else_is_there():
    """The strict half is untouched: a human word cannot rescue this."""
    evidence = by_label(
        chunk(
            "E1",
            "Men use it too, but in the trial the horses received 300 milligrams per week "
            "each.",
        )
    )
    report, rejected = validate_dose(
        dose(
            "clinical_trial",
            ["E1"],
            ["the horses received 300 milligrams per week"],
            dose={"value": 300, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert report is None
    assert "supporting span describes animal dosing" in rejected["reason"]


# -- what the source actually said -------------------------------------------
def test_an_amount_with_no_stated_frequency_gains_none():
    evidence = by_label(
        chunk("E1", "Each vial was dosed at 500 mg and the men split it however they liked.")
    )
    report, rejected = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["dosed at 500 mg"],
            dose={"value": 500, "unit": "mg"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.dose.as_dict() == {"value": 500, "unit": "mg"}
    assert report.frequency is None
    assert report.normalized is None, "a weekly figure cannot be derived without a frequency"
    assert "frequency" not in report.as_frontmatter()
    assert "normalized" not in report.as_frontmatter()


def test_every_other_day_normalizes_to_a_weekly_figure_marked_derived():
    evidence = by_label(
        chunk("E1", "Users take 50 mg every other day, which is the schedule he recommends.")
    )
    report, rejected = validate_dose(
        dose(
            "author_opinion",
            ["E1"],
            ["50 mg every other day"],
            dose={"value": 50, "unit": "mg"},
            frequency={"every": 2, "unit": "day"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    rendered = report.as_frontmatter()
    # The reported form is untouched...
    assert rendered["dose"] == {"value": 50, "unit": "mg"}
    assert rendered["frequency"] == {"every": 2, "unit": "day"}
    # ...and the derived figure is separate, and says it is derived.
    assert rendered["normalized"] == {
        "amount_per_week": {"value": 175, "unit": "mg/week", "derived": True}
    }
    assert "175" not in report.reported_text, "the derived number is not source text"


@pytest.mark.parametrize(
    "amount, frequency, expected",
    [
        (Quantity(unit="mg", value=20), Frequency(count=1, period="day"), 140),
        (Quantity(unit="mg", value=50), Frequency(every=2, unit="day"), 175),
        (Quantity(unit="mg", value=500), Frequency(count=1, period="week"), 500),
        (Quantity(unit="mcg", value=100), Frequency(count=1, period="day"), 700),
        (Quantity(unit="mg", value=250), Frequency(count=2, period="week"), 500),
    ],
)
def test_weekly_normalization_is_arithmetic(amount, frequency, expected):
    result = weekly_amount(amount, frequency)
    assert result.as_dict()["value"] == expected
    assert result.unit == f"{amount.unit}/week"


def test_normalization_never_converts_the_unit_scale():
    """100 mcg/day is 700 mcg/week, not 0.7 mg/week.

    Rewriting the unit to look tidier moves the figure further from anything a
    source wrote, and assumes every compound is dosed in mass units.
    """
    result = weekly_amount(Quantity(unit="mcg", value=100), Frequency(count=1, period="day"))
    assert result.unit == "mcg/week"


def test_conflicting_dose_reports_are_kept_apart():
    """Two sources, two ranges, two entries. No merge and no average."""
    low = chunk("E1", "Some men report 200 to 300 mg per week and are happy there.")
    high = chunk("E2", "Other users push it to 400 to 600 mg per week for a blast.")
    evidence = by_label(low, high)
    entries = []
    for label, span, low_value, high_value in (
        ("E1", "200 to 300 mg per week", 200, 300),
        ("E2", "400 to 600 mg per week", 400, 600),
    ):
        report, rejected = validate_dose(
            dose(
                "performance_use_report",
                [label],
                [span],
                dose={"min": low_value, "max": high_value, "unit": "mg"},
                frequency={"count": 1, "period": "week"},
            ),
            evidence,
            policy=POLICY,
        )
        assert rejected is None
        entries.append(report)

    from dmm.generation.metadata import merge_entries

    kept = merge_entries(entries)
    assert len(kept) == 2, "distinct reports must not collapse into one"
    assert [entry.dose.as_dict() for entry in kept] == [
        {"min": 200, "max": 300, "unit": "mg"},
        {"min": 400, "max": 600, "unit": "mg"},
    ]


def test_identical_reports_from_two_sources_become_one_entry_with_both_refs():
    first = chunk("E1", "Men commonly run 300 to 500 mg per week of it.", source_id="a")
    second = chunk("E2", "Guys usually take 300 to 500 mg per week here too.", source_id="b")
    evidence = by_label(first, second)
    entries = []
    for label, span in (("E1", "300 to 500 mg per week"), ("E2", "300 to 500 mg per week")):
        report, _ = validate_dose(
            dose(
                "performance_use_report",
                [label],
                [span],
                dose={"min": 300, "max": 500, "unit": "mg"},
                frequency={"count": 1, "period": "week"},
            ),
            evidence,
            policy=POLICY,
        )
        entries.append(report)

    from dmm.generation.metadata import merge_entries

    kept = merge_entries(entries)
    assert len(kept) == 1
    assert kept[0].grounding.evidence_ids == ["E1", "E2"]


def test_a_nuance_line_the_evidence_does_not_carry_is_dropped():
    evidence = by_label(
        chunk(
            "E1",
            "Experienced users report 600 mg per week, and he is clear that this is not a "
            "beginner range.",
        )
    )
    report, rejected = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["Experienced users report 600 mg per week"],
            dose={"value": 600, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
            nuance=[
                "The source describes this for experienced users, not beginners.",
                "This dose is generally considered safe with proper bloodwork.",
            ],
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert len(report.nuance) == 1
    assert "experienced users" in report.nuance[0].lower()


# -- grounding refusals ------------------------------------------------------
def test_a_dose_absent_from_the_cited_evidence_is_rejected():
    evidence = by_label(chunk("E1", "Men commonly report 300 mg per week on this compound."))
    report, rejected = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["Men commonly report 300 mg per week"],
            dose={"value": 500, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert report is None
    assert rejected["reason"] == "numbers not in the quoted span: 500"


def test_a_dose_the_model_calculated_is_rejected():
    """Measured on a live run, and the worst thing this feature can do.

    The passage says 50 milligrams every 10 to 14 days. The extractor published
    100 mg once a week — it had done the arithmetic, badly, and `100` happened to
    appear elsewhere in the same 1,400-character chunk, so an evidence-wide
    numeric check passed it. The span the model quotes is its own statement of
    the claim, so that is where the claim's numbers have to be.
    """
    evidence = by_label(
        chunk(
            "E1",
            "The clinical dose for men is 50 milligrams administered every 10 to 14 days. "
            "Elsewhere the same speaker mentions 100 and 200 milligram vials.",
        )
    )
    report, rejected = validate_dose(
        dose(
            "clinical_trial",
            ["E1"],
            ["The clinical dose for men is 50 milligrams administered every 10 to 14 days"],
            dose={"value": 100, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert report is None
    assert rejected["reason"] == "numbers not in the quoted span: 100"


def test_two_doses_in_one_span_do_not_get_paired_across_each_other():
    """Measured, and the subtlest failure this feature has produced.

    A garbled transcript reads "planning on 50 milligrams three times per week
    it took me six weeks to get there 25 milligrams per week". The extractor
    took the 25 from one sentence and the three-times-a-week from the other and
    published 75 mg/week. Every individual check passed: 25 is in the span,
    "three times per week" is in the span, the unit is there, the population is
    human. Nobody said 75.

    What the span fails to determine is which amount the *schedule* belongs to,
    so the schedule is what is dropped. The amount is written against the unit
    right here and survives; no weekly figure is derived, which is the whole
    point. Refusing the entry outright also threw away a true amount — and on
    this very span the source does say "25 milligrams per week".
    """
    evidence = by_label(
        chunk(
            "E1",
            "Most users are planning on 50 milligrams three times per week it took me six "
            "weeks to get there 25 milligrams per week right",
        )
    )
    report, rejected = validate_dose(
        dose(
            "community_report",
            ["E1"],
            [
                "planning on 50 milligrams three times per week it took me six weeks to "
                "get there 25 milligrams per week"
            ],
            dose={"value": 25, "unit": "mg"},
            frequency={"count": 3, "period": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.dose.as_dict() == {"value": 25, "unit": "mg"}
    assert report.frequency is None, "the schedule is what the span cannot settle"
    assert report.normalized is None, "and so nobody is told 75"


def test_a_range_cannot_be_read_out_of_a_list_of_amounts():
    """Two ends picked from a list is the fabrication, and has no half worth keeping."""
    evidence = by_label(
        chunk("E1", "People run 12.5 micrograms, 25 micrograms, 37.5 micrograms and 50 micrograms.")
    )
    report, rejected = validate_dose(
        dose(
            "community_report",
            ["E1"],
            ["12.5 micrograms, 25 micrograms, 37.5 micrograms and 50 micrograms"],
            dose={"min": 12.5, "max": 37.5, "unit": "mcg"},
        ),
        evidence,
        policy=POLICY,
    )
    assert report is None
    assert "a range cannot be read out of them" in rejected["reason"]


def test_a_range_is_one_amount_not_two():
    """The ambiguity guard must not fire on "between 300 and 500 mg per week"."""
    evidence = by_label(chunk("E1", PERFORMANCE))
    report, rejected = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["between 300 and 500 mg per week"],
            dose={"min": 300, "max": 500, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.normalized.as_dict() == {"min": 300, "max": 500, "unit": "mg/week"}


def test_a_number_with_no_unit_beside_it_in_the_span_is_not_a_dose():
    """Measured: "If you're 270 or 300 pounds, the same amount in your weekly
    dose" was read as 270-300 mg. Those are body weights.

    Both numbers are in the span and the span mentions a dose, so every earlier
    check passed. What makes a number an amount is a source attaching a unit
    to it, and nothing in that sentence does.
    """
    evidence = by_label(
        chunk(
            "E1",
            "Earlier he mentions running 150 milligrams himself. If you're 270 or 300 "
            "pounds, men should keep the same amount in your weekly dose of it.",
        )
    )
    report, rejected = validate_dose(
        dose(
            "community_report",
            ["E1"],
            ["If you're 270 or 300 pounds, men should keep the same amount in your weekly dose"],
            dose={"min": 270, "max": 300, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert report is None
    assert rejected["reason"] == "the quoted span states no amount in mg"


def test_a_range_does_not_also_carry_a_point_value():
    """Models emit `{"value": 75, "min": 75, "max": 350}`.

    A consumer reading `value` would then show 75 where the source said 75 to
    350. The range is the claim.
    """
    evidence = by_label(
        chunk("E1", "Men report the deleterious doses between 75 milligrams to 350 milligrams weekly.")
    )
    report, rejected = validate_dose(
        dose(
            "community_report",
            ["E1"],
            ["the deleterious doses between 75 milligrams to 350 milligrams weekly"],
            dose={"value": 75, "min": 75, "max": 350, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.dose.as_dict() == {"min": 75, "max": 350, "unit": "mg"}


def test_a_unit_carrying_its_own_schedule_is_still_a_dose():
    """Measured, and it cost every dose on a full trenbolone run.

    The extractor answered `{"unit": "mg/week"}` with no `frequency` on 14 of 17
    entries and `{"unit": "mg/day"}` on the other three. `mg/week` is not a dose
    unit, so all seventeen were refused and the report published
    `reported_dosing: []` — while the entries themselves were right.
    """
    evidence = by_label(
        chunk(
            "E1",
            "For men the sustainable dose is 50 to 75 milligrams intramuscularly or "
            "subcutaneously weekly, and more than that gets deleterious.",
        )
    )
    report, rejected = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["50 to 75 milligrams intramuscularly or subcutaneously weekly"],
            dose={"min": 50, "max": 75, "unit": "mg/week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.dose.as_dict() == {"min": 50, "max": 75, "unit": "mg"}
    assert report.frequency.as_dict() == {"count": 1, "period": "week"}
    assert report.normalized.as_dict() == {"min": 50, "max": 75, "unit": "mg/week"}


def test_a_dose_stated_by_volume_is_recorded_as_written():
    """Schema 6's other half. The omega-3 run refused four of these.

    `{"unit": "tbsp", "value": 1}` and three `mL` entries were all refused with
    "no amount with a supported unit", which was a correct refusal against a
    twelve-member enum and four real doses the report did not carry. Liquid is
    the ordinary form for most of the OTC shelf.

    "one tablespoon" and not "a tablespoon": the span has to state the figure,
    the same as for every other unit. `a` is not a number and is not taught to be
    one, which is the existing guard doing its job rather than a gap in this one.
    """
    evidence = by_label(
        chunk("E1", "Most people take one tablespoon of fish oil with their first meal.")
    )
    report, rejected = validate_dose(
        dose(
            "community_report",
            ["E1"],
            ["take one tablespoon of fish oil"],
            dose={"value": 1, "unit": "tbsp"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.dose.as_dict() == {"value": 1, "unit": "tbsp"}


def test_a_volume_never_gets_a_derived_weekly_figure():
    """The guard that had to ship with the unit, not after it.

    `weekly_amount` is called unconditionally, so `5 mL twice a day` would
    otherwise publish `70 mL/week` into `normalized` -- the block FORMAT.md tells
    a consumer is safe to sum. The arithmetic is right and the figure is
    meaningless: a volume is comparable only with another volume of the same
    preparation, and nothing in the record says what that is.
    """
    evidence = by_label(chunk("E1", "I run 5 ml twice a day of the liquid."))
    report, rejected = validate_dose(
        dose(
            "community_report",
            ["E1"],
            ["5 ml twice a day"],
            dose={"value": 5, "unit": "mL"},
            frequency={"count": 2, "period": "day"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.dose.as_dict() == {"value": 5, "unit": "mL"}
    assert report.frequency.as_dict() == {"count": 2, "period": "day"}
    assert report.normalized is None, "a weekly volume is arithmetic we decline to publish"


def test_a_container_volume_is_not_a_dose():
    """The `mL` hazard, and the reason the unit needed a guard at all.

    The corpus writes 618 spans with a figure against `ml`, and 62 of them name a
    vial, amp or bottle. "A 10 ml vial" states what is in the bottle, not what
    anybody took, and every other gate would pass it: real quotation, real
    number, real unit, right compound.
    """
    evidence = by_label(chunk("E1", "It comes in a 10 ml vial and you pin twice a week."))
    report, rejected = validate_dose(
        dose(
            "community_report",
            ["E1"],
            ["comes in a 10 ml vial"],
            dose={"value": 10, "unit": "mL"},
        ),
        evidence,
        policy=POLICY,
    )
    assert report is None
    assert rejected is not None


def test_a_concentration_is_not_a_dose():
    """The other `mL` sense, 127 occurrences. `250 mg/ml` says how strong
    the preparation is; it is not an amount and it is not 250 of anything taken.
    """
    evidence = by_label(chunk("E1", "The gear is dosed at 250 mg/ml so the pin is small."))
    report, rejected = validate_dose(
        dose(
            "community_report",
            ["E1"],
            ["dosed at 250 mg/ml"],
            dose={"value": 250, "unit": "mL"},
        ),
        evidence,
        policy=POLICY,
    )
    assert report is None
    assert rejected is not None


def test_a_volume_and_a_mass_in_one_span_are_never_reconciled():
    """A span carrying both figures determines neither for the other.

    "5 ml of a 250 mg/ml solution" is 1250 mg, and this pipeline does not do that
    multiplication -- the same rule that stops `5 mg/kg` becoming `400 mg`. The
    volume is recorded as the volume and the concentration is not recorded.
    """
    evidence = by_label(chunk("E1", "I draw 5 ml of a 250 mg/ml solution every week."))
    report, rejected = validate_dose(
        dose(
            "community_report",
            ["E1"],
            ["draw 5 ml of a 250 mg/ml solution"],
            dose={"value": 5, "unit": "mL"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.dose.as_dict() == {"value": 5, "unit": "mL"}
    assert report.normalized is None


def test_a_schedule_split_out_of_a_unit_is_grounded_like_any_other():
    """The suffix proposes a frequency; the evidence still has to support it.

    Nothing is asserted that the passage does not say. A dose written `mg/week`
    in a passage that never says "weekly" keeps its amount and loses the
    schedule, exactly as it would have if the extractor had used the field.
    """
    evidence = by_label(chunk("E1", "Most men in the survey reported taking 300 milligrams."))
    report, rejected = validate_dose(
        dose(
            "observational",
            ["E1"],
            ["reported taking 300 milligrams"],
            dose={"value": 300, "unit": "mg/week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.dose.as_dict() == {"value": 300, "unit": "mg"}
    assert report.frequency is None
    assert report.normalized is None, "no schedule, no derived weekly figure"


def test_a_per_body_weight_unit_is_never_split():
    """`mg/kg` is a different kind of quantity, not an amount with a schedule."""
    assert split_unit_schedule("mg/kg") == ("mg/kg", None)
    assert split_unit_schedule("mg/kg/day")[0] == "mg/kg/day"
    assert split_unit_schedule("mg/lb") == ("mg/lb", None)
    unit, frequency = split_unit_schedule("mcg/day")
    assert unit == "mcg"
    assert frequency.period == "day"


def test_the_entrys_own_frequency_field_wins_over_the_suffix():
    evidence = by_label(
        chunk("E1", "The guy was using 100 milligrams every other day through the block.")
    )
    report, rejected = validate_dose(
        dose(
            "author_opinion",
            ["E1"],
            ["100 milligrams every other day"],
            dose={"value": 100, "unit": "mg/week"},
            frequency={"every": 2, "unit": "day"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.frequency.as_dict() == {"every": 2, "unit": "day"}
    assert report.normalized.as_dict() == {"value": 350, "unit": "mg/week"}


def test_a_per_weight_span_recorded_as_an_absolute_amount_becomes_the_rule():
    """Measured, and the largest error this feature has produced.

    The span "one milligram per one pound of body weight" was recorded as `1 mg`
    weekly. For a 200-pound reader the source said 200 mg and the report said 1
    — wrong by a factor of the reader's own body weight, which is far worse than
    saying nothing.

    The span writes the unit out, so it is read rather than guessed at, and the
    entry becomes the rule the source stated. Nothing is inferred here: the
    number and the per-weight unit are both inside the quotation.
    """
    evidence = by_label(
        chunk(
            "E1",
            "Men shouldn't exceed one milligram per one pound of body weight in the "
            "off-season.",
        )
    )
    report, rejected = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["one milligram per one pound of body weight"],
            dose={"value": 1, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.dose.as_dict() == {"value": 1, "unit": "mg/lb", "basis": "body_weight"}
    # The passage states no schedule, so no weekly figure is derived from one.
    assert report.normalized is None

    # Recorded with the per-weight unit, the same span is accepted unchanged.
    report, rejected = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["one milligram per one pound of body weight"],
            dose={"value": 1, "unit": "mg/lb"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.dose.as_dict() == {"value": 1, "unit": "mg/lb", "basis": "body_weight"}


def test_the_rule_is_preferred_over_the_example_the_source_worked_out():
    """The claim is the rule; the numbers after "therefore" illustrate it.

    Both are things the source said, so nothing published was false — but a
    reader at 180 pounds was being shown a figure computed for a 225-pound one,
    and the general claim behind it was thrown away.
    """
    evidence = by_label(
        chunk(
            "E1",
            "The rule I use is 1 mg/lb, therefore a 225 lb person would use 225 mg a "
            "week and no more than that.",
        )
    )
    report, rejected = validate_dose(
        dose(
            "author_opinion",
            ["E1"],
            ["1 mg/lb, therefore a 225 lb person would use 225 mg a week"],
            dose={"value": 225, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.dose.as_dict() == {"value": 1, "unit": "mg/lb", "basis": "body_weight"}
    # The wording published beside the figure has to be the wording that states
    # the rule, not the sentence about one particular body weight.
    assert "1 mg/lb" in report.reported_text


def test_an_absolute_dose_beside_a_rule_is_not_rewritten_into_it():
    """A recovered rule has to account for the amount that was recorded.

    A span may state a rule and an unrelated absolute dose in one breath. The old
    behaviour refused the entry; quietly swapping in the rule would be worse,
    because it publishes a claim about a different population.
    """
    evidence = by_label(
        chunk(
            "E1",
            "The trials used 5 mg/kg, but bodybuilders take 500 mg a week and do not "
            "think about body weight at all.",
        )
    )
    report, rejected = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["The trials used 5 mg/kg, but bodybuilders take 500 mg a week"],
            dose={"value": 500, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert report is None
    assert "per unit of body weight" in rejected["reason"]


def test_a_per_weight_span_with_no_readable_rule_is_still_refused():
    """No number written against the unit is no rule, only a hint of one."""
    evidence = by_label(
        chunk(
            "E1",
            "He doses it per pound of body weight, and ended up around 300 milligrams "
            "a week in the end.",
        )
    )
    report, rejected = validate_dose(
        dose(
            "author_opinion",
            ["E1"],
            ["doses it per pound of body weight, and ended up around 300 milligrams"],
            dose={"value": 300, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert report is None
    assert "per unit of body weight" in rejected["reason"]


def test_a_rule_is_never_derived_from_a_body_weight_the_passage_mentions():
    """Dividing a dose by a weight produces a rule nobody wrote.

    The point is to prefer a rule that is *there*. This span states an absolute
    dose and a body weight and no rule at all, so it stays the absolute dose the
    source reported.
    """
    evidence = by_label(
        chunk("E1", "At 200 pounds the guy was running 400 milligrams a week of it.")
    )
    report, rejected = validate_dose(
        dose(
            "author_opinion",
            ["E1"],
            ["At 200 pounds the guy was running 400 milligrams a week"],
            dose={"value": 400, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert report.dose.as_dict() == {"value": 400, "unit": "mg"}, "2 mg/lb is nobody's claim"


def test_the_animal_gate_still_closes_on_a_recovered_rule():
    """Recovering a rule widens the animal gate rather than escaping it.

    A per-body-weight dose is refused when an animal term appears anywhere in the
    cited evidence, not merely in the quoted span — and an entry that becomes a
    per-body-weight dose here answers to that wider gate, which is what keeps
    veterinary dosing out after the old unit ban was lifted.
    """
    evidence = by_label(
        chunk(
            "E1",
            "In the cattle work the implant delivered 1 mg/lb, therefore a 500 lb "
            "steer received 500 mg over the period.",
        )
    )
    report, rejected = validate_dose(
        dose(
            "clinical_trial",
            ["E1"],
            ["1 mg/lb, therefore a 500 lb steer received 500 mg"],
            dose={"value": 500, "unit": "mg"},
        ),
        evidence,
        policy=POLICY,
    )
    assert report is None
    assert "animal dosing" in rejected["reason"]


def test_a_range_whose_ends_are_equal_is_a_single_figure():
    quantity = read_quantity({"min": 1, "max": 1, "unit": "mg"}, units=("mg",))
    assert quantity.as_dict() == {"value": 1, "unit": "mg"}


def test_a_dose_of_a_different_substance_is_not_this_compounds_dose():
    """Measured, and the most dangerous thing this feature has published.

    A passage about trenbolone-induced insomnia mentions "my favorite sleep
    stack is 100 milligrams to 200 milligrams of 5-HT". That was recorded as a
    trenbolone dose and normalized to 700-1400 mg/week. Every other check
    passed — human, in-span, unit present, unambiguous, correct arithmetic. It
    was simply a dose of something else.
    """
    evidence = by_label(
        chunk(
            "E1",
            "Insomnia is common on trenbolone. Men ask what I take: my favorite sleep "
            "stack is 100 milligrams to 200 milligrams of 5-HTP before bed.",
        )
    )
    report, rejected = validate_dose(
        dose(
            "author_opinion",
            ["E1"],
            ["my favorite sleep stack is 100 milligrams to 200 milligrams of 5-HTP"],
            dose={"min": 100, "max": 200, "unit": "mg"},
            frequency={"count": 1, "period": "day"},
        ),
        evidence,
        policy=POLICY,
        compound_terms=["Trenbolone", "Tren", "Parabolan"],
    )
    assert report is None
    assert "not to this compound" in rejected["reason"]


def test_a_dose_whose_clause_names_another_compound_is_refused():
    """Measured on a live trenbolone run, and every other gate passed.

    "750 milligrams testosterone intramuscularly weekly" was published as a
    trenbolone dose of 750 mg/week. It is a real human dose, correctly quoted,
    unambiguous, in the evidence — and it belongs to a different drug. The `of`
    check above could not see it, because the source did not write `of`, so the
    clause carrying the amount answers the same locality question a route's
    clause has always answered.
    """
    evidence = by_label(
        chunk("E1", "Most guys take 750 milligrams testosterone intramuscularly weekly.")
    )
    report, rejected = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["750 milligrams testosterone intramuscularly weekly"],
            dose={"value": 750, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
        compound_terms=TREN_TERMS,
        foreign_names=OTHERS,
    )
    assert report is None
    assert "not to this compound" in rejected["reason"]


def test_a_dose_in_a_clause_naming_no_substance_still_inherits_the_passage():
    """The common shape, and it must stay untouched by the check above."""
    evidence = by_label(
        chunk("E1", "For men the dose is 50 to 75 milligrams intramuscularly weekly.")
    )
    report, rejected = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["50 to 75 milligrams intramuscularly weekly"],
            dose={"min": 50, "max": 75, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
        compound_terms=TREN_TERMS,
        foreign_names=OTHERS,
    )
    assert rejected is None
    assert report.dose.as_dict() == {"min": 50, "max": 75, "unit": "mg"}


def test_a_dose_attributed_to_this_compound_by_name_survives():
    evidence = by_label(
        chunk("E1", "Most men I know takes 150 milligrams of trenbolone acetate per week.")
    )
    report, rejected = validate_dose(
        dose(
            "author_opinion",
            ["E1"],
            ["takes 150 milligrams of trenbolone acetate per week"],
            dose={"value": 150, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
        compound_terms=["Trenbolone", "Tren"],
    )
    assert rejected is None
    assert report.dose.as_dict() == {"value": 150, "unit": "mg"}


def test_a_dose_that_names_no_substance_inherits_the_passage():
    """"50 to 75 milligrams weekly" attributes nothing, so nothing is checked.

    Most doses read this way, and requiring every span to name the compound
    would discard them — the guard only fires when a span positively names
    something else.
    """
    evidence = by_label(
        chunk("E1", "For men, the tolerable dose is 50 to 75 milligrams weekly on trenbolone.")
    )
    report, rejected = validate_dose(
        dose(
            "author_opinion",
            ["E1"],
            ["the tolerable dose is 50 to 75 milligrams weekly"],
            dose={"min": 50, "max": 75, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
        compound_terms=["Trenbolone", "Tren"],
    )
    assert rejected is None
    assert report.dose.as_dict() == {"min": 50, "max": 75, "unit": "mg"}


def test_a_dose_of_zero_is_not_a_reported_dose():
    """"For women the tolerable dose is zero milligrams weekly" is a real remark.

    It is also the absence of a dose, and rendering it as `0 mg/week` puts it in
    a list a frontend displays as things people took.
    """
    evidence = by_label(
        chunk("E1", "For women, the sustainable and tolerable dose is zero milligrams weekly.")
    )
    report, rejected = validate_dose(
        dose(
            "author_opinion",
            ["E1"],
            ["the sustainable and tolerable dose is zero milligrams weekly"],
            dose={"value": 0, "unit": "mg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert report is None
    assert "zero" in rejected["reason"]


def test_an_item_citing_an_evidence_id_that_does_not_exist_is_rejected():
    evidence = by_label(chunk("E1", UNDECYLENATE))
    result, rejected = validate_ester(
        ester("Undecylenate", ["E99"], ["boldenone undecylenate"]), evidence, policy=POLICY
    )
    assert result is None
    assert rejected["reason"] == "no valid evidence cited"


def test_an_item_whose_span_is_not_in_its_evidence_is_rejected():
    evidence = by_label(chunk("E1", UNDECYLENATE))
    result, rejected = validate_ester(
        ester("Undecylenate", ["E1"], ["the undecylenate ester was withdrawn in 1998"]),
        evidence,
        policy=POLICY,
    )
    assert result is None
    assert rejected["reason"] == "no supporting span appears in the cited evidence"


def test_a_unit_the_evidence_does_not_use_is_rejected():
    evidence = by_label(chunk("E1", "Men commonly report 300 mg per week on this compound."))
    report, rejected = validate_dose(
        dose(
            "performance_use_report",
            ["E1"],
            ["Men commonly report 300 mg per week"],
            dose={"value": 300, "unit": "mcg"},
            frequency={"count": 1, "period": "week"},
        ),
        evidence,
        policy=POLICY,
    )
    assert report is None
    assert "'mcg' is not in the cited evidence" in rejected["reason"]


# -- pharmacokinetics and monitoring -----------------------------------------
def test_a_pk_parameter_the_evidence_never_named_is_rejected():
    """`active life: 2-3 days` supports active_life and nothing else.

    Filing that figure under `terminal_half_life` would manufacture a
    measurement nobody made.
    """
    evidence = by_label(chunk("E1", "Active life: 2-3 days. Anabolic/Androgenic ratio: 500/500."))
    value, rejected = validate_pk(
        {
            "parameter": "terminal_half_life",
            "min": 2,
            "max": 3,
            "unit": "day",
            "evidence_ids": ["E1"],
            "supporting_spans": ["Active life: 2-3 days"],
        },
        evidence,
        policy=POLICY,
    )
    assert value is None
    assert rejected["reason"] == "the evidence does not name this parameter"

    value, rejected = validate_pk(
        {
            "parameter": "active_life",
            "min": 2,
            "max": 3,
            "unit": "day",
            "evidence_ids": ["E1"],
            "supporting_spans": ["Active life: 2-3 days"],
        },
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert value.as_frontmatter() == {
        "parameter": "active_life",
        "min": 2,
        "max": 3,
        "unit": "day",
        "evidence_refs": ["E1"],
    }


def test_a_pk_figure_is_read_out_of_its_span_when_the_model_omits_it():
    """Measured: the extractor gives the parameter, the unit and the span, and
    leaves `value` out because the span already carries the number.

    Reading it out of the already-verified span is deterministic work over
    source text, and it is grounded by construction — the span was matched
    against the evidence before this ran. Word-numbers and ranges both work.
    """
    evidence = by_label(
        chunk("E1", "Active life: 2-3 days. Its half-life is eight days for the hex ester.")
    )
    ranged, rejected = validate_pk(
        {
            "parameter": "active_life",
            "unit": "day",
            "evidence_ids": ["E1"],
            "supporting_spans": ["Active life: 2-3 days"],
        },
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert ranged.quantity.as_dict() == {"min": 2, "max": 3, "unit": "day"}

    spelled, rejected = validate_pk(
        {
            "parameter": "half_life",
            "unit": "day",
            "evidence_ids": ["E1"],
            "supporting_spans": ["half-life is eight days"],
        },
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert spelled.quantity.as_dict() == {"value": 8, "unit": "day"}


def test_a_figure_read_from_a_span_that_does_not_name_the_parameter_is_refused():
    """Measured: `half_life: 140 day`, read from a span about a 140 mg implant.

    The passage containing the word "half-life" somewhere is not the same as this
    quotation being about one. The span is the model's own quotation of the claim
    it is making, which is the standard a dose's amount is already held to.
    """
    evidence = by_label(
        chunk(
            "E1",
            "The half-life question comes up constantly. 140 milligrams tremble acetate "
            "implants were the veterinary product.",
        )
    )
    value, rejected = validate_pk(
        {
            "parameter": "half_life",
            "unit": "day",
            "evidence_ids": ["E1"],
            "supporting_spans": ["140 milligrams tremble acetate implants"],
        },
        evidence,
        policy=POLICY,
    )
    assert value is None
    assert "no value with a supported unit" in rejected["reason"]


def test_a_figure_is_read_with_the_unit_the_span_wrote_beside_it():
    """Measured: "detectable over 72 hours" was published as 72 **days**.

    The extractor named the unit in its own field and named it wrongly. A number
    and its unit are written together or the reading is a guess.
    """
    evidence = by_label(
        chunk(
            "E1",
            "Oral trenbolone has no ester, and its half-life means it is detectable "
            "over 72 hours.",
        )
    )
    value, rejected = validate_pk(
        {
            "parameter": "half_life",
            "unit": "day",
            "evidence_ids": ["E1"],
            "supporting_spans": ["half-life means it is detectable over 72 hours"],
        },
        evidence,
        policy=POLICY,
    )
    assert value is None, "72 hours is not 72 days"
    assert rejected is not None


def test_an_ambiguous_span_yields_no_pk_figure():
    """Two figures in one span is a guess about which the parameter means."""
    evidence = by_label(
        chunk("E1", "Its clearance is fast, peaking in 2 hours and gone within 30 hours.")
    )
    value, rejected = validate_pk(
        {
            "parameter": "clearance",
            "unit": "hour",
            "evidence_ids": ["E1"],
            "supporting_spans": ["peaking in 2 hours and gone within 30 hours"],
        },
        evidence,
        policy=POLICY,
    )
    assert value is None
    assert rejected["reason"] == "no value with a supported unit"


def test_disagreeing_pk_figures_both_survive():
    first = chunk("E1", "Active life: 2-3 days for the acetate ester.")
    second = chunk("E2", "He puts the active life closer to 4 days in practice.")
    evidence = by_label(first, second)
    values = []
    for label, span, payload in (
        ("E1", "Active life: 2-3 days", {"min": 2, "max": 3}),
        ("E2", "active life closer to 4 days", {"value": 4}),
    ):
        value, rejected = validate_pk(
            {
                "parameter": "active_life",
                "unit": "day",
                "evidence_ids": [label],
                "supporting_spans": [span],
                **payload,
            },
            evidence,
            policy=POLICY,
        )
        assert rejected is None
        values.append(value)

    from dmm.generation.metadata import merge_entries

    assert len(merge_entries(values)) == 2, "sources may disagree; both entries stand"


def test_a_monitoring_marker_carries_its_category():
    evidence = by_label(
        chunk("E1", "Hematocrit climbs on this compound and needs watching in most men.")
    )
    found, rejected = validate_marker(
        {
            "marker": "hematocrit",
            "relevance": "high",
            "evidence_ids": ["E1"],
            "supporting_spans": ["Hematocrit climbs on this compound"],
        },
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert [item.as_frontmatter() for item in found] == [
        {
            "marker": "hematocrit",
            "category": "hematology",
            "relevance": "high",
            "evidence_refs": ["E1"],
        }
    ]


def test_a_marker_named_the_way_the_passage_writes_it_is_recognised():
    """Measured: seven markers lost on one trenbolone run to a key lookup.

    The model is told to read the passage, so it answers with the passage's
    words — "c-reactive protein", "red blood cell count" — and both of those are
    spellings `config/metadata_objectives.yaml` already records. Routes and forms
    have resolved through that table since the first run; monitoring did not.
    """
    evidence = by_label(
        chunk(
            "E1",
            "C-reactive protein and the red blood cell count both climb, so watch them.",
        )
    )
    found, rejected = validate_marker(
        {
            "marker": "c-reactive protein",
            "evidence_ids": ["E1"],
            "supporting_spans": ["C-reactive protein and the red blood cell count both climb"],
        },
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    assert [item.marker for item in found] == ["crp"]


def test_a_value_naming_several_markers_keeps_the_ones_the_evidence_carries():
    """A passage listing three enzymes is answered with three, not discarded."""
    evidence = by_label(
        chunk("E1", "Watch AST and ALT closely; GGT is the one people forget.")
    )
    found, rejected = validate_marker(
        {
            "marker": "AST/ALT/GGT/Bilrubin",
            "evidence_ids": ["E1"],
            "supporting_spans": ["Watch AST and ALT closely; GGT is the one people forget"],
        },
        evidence,
        policy=POLICY,
    )
    assert rejected is None
    # The misspelling resolves to nothing and drops out; the three real ones stay.
    assert [item.marker for item in found] == ["ast", "alt", "ggt"]


def test_a_marker_the_evidence_does_not_mention_is_rejected():
    evidence = by_label(chunk("E1", "Hematocrit climbs on this compound and needs watching."))
    found, rejected = validate_marker(
        {
            "marker": "prolactin",
            "evidence_ids": ["E1"],
            "supporting_spans": ["Hematocrit climbs on this compound"],
        },
        evidence,
        policy=POLICY,
    )
    assert found is None
    assert rejected["reason"] == "the marker is not in the cited evidence"


# -- the extractor over a fixed evidence set ---------------------------------
class StubRetriever:
    """Returns a fixed evidence set, so the extractor can be run without Qdrant.

    What is under test here is the stage: its union and labelling, the prompts it
    builds, and what its validators let through. Retrieval itself is exercised
    against a real embedded index in `test_retrieval.py` and below.
    """

    def __init__(self, evidence: list[Evidence]) -> None:
        self.evidence = evidence
        self.calls: list[tuple[tuple[str, ...], int | None]] = []
        # Which domain each call named for the graph channel, so a test can
        # assert that a domain pass offers one and an identity pass does not.
        self.graph_domains: list[str] = []

    def retrieve(self, queries, *, aliases=(), limit=None, demote=(), graph_domain=""):
        self.calls.append((tuple(queries), limit))
        self.graph_domains.append(graph_domain)
        items = [
            Evidence(
                doc_id=item.doc_id,
                kind=item.kind,
                text=item.text,
                score=item.score,
                payload=item.payload,
            )
            for item in self.evidence
        ]
        return RetrievalRun(queries=list(queries), evidence=items, pool=items)


def label_for(prompt: str, needle: str) -> str:
    """The evidence ID whose rendered block contains ``needle``."""
    position = prompt.index(needle)
    found = [match for match in re.finditer(r"\[E\d+\]", prompt) if match.start() < position]
    assert found, f"no evidence marker precedes {needle!r}"
    return found[-1].group(0).strip("[]")


def metadata_llm(routes) -> ScriptedLLM:
    return ScriptedLLM(routes)


def run_extractor(config, evidence, routes, *, drug="trenbolone", aliases=("Tren",)):
    llm = metadata_llm(routes)
    extractor = MetadataExtractor(llm, config, retriever=StubRetriever(evidence))
    return extractor.extract(drug=drug, aliases=list(aliases)), llm


def test_the_extractor_works_from_chunks_alone():
    """Facts are optional. Every report predates most of them."""
    from dmm.config import load_config

    config = load_config(Path("config/pipeline.yaml"))
    evidence = [chunk("x", MULTI_ESTER)]

    def identity(prompt: str) -> dict:
        label = label_for(prompt, "Trenbolone acetate")
        return {
            "esters": [ester("Acetate", [label], ["Trenbolone acetate"])],
            "routes": [],
            "forms": [],
        }

    metadata, _ = run_extractor(config, evidence, [("identity metadata for", identity)])
    assert [item.id for item in metadata.esters] == ["acetate"]
    assert metadata.evidence[0]["kind"] == "chunk"


def test_the_extractor_works_from_an_atomic_fact_and_keeps_its_provenance():
    """A fact improves this automatically; it is never a prerequisite.

    The fact's parent chunk id, its source id and its locator all have to survive
    into the metadata evidence record, or a reference in the frontmatter resolves
    to nothing a reviewer can open.
    """
    from dmm.config import load_config

    config = load_config(Path("config/pipeline.yaml"))
    statement = "Trenbolone hexahydrobenzylcarbonate has an active life of 14 days."
    evidence = [fact("x", statement, source_id="wiki-tren", chunk_id="parent-42")]

    def pharmacology(prompt: str) -> dict:
        label = label_for(prompt, "hexahydrobenzylcarbonate")
        return {
            "pharmacokinetics": [
                {
                    "parameter": "active_life",
                    "value": 14,
                    "unit": "day",
                    "ester": "hexahydrobenzylcarbonate",
                    "evidence_ids": [label],
                    "supporting_spans": ["active life of 14 days"],
                }
            ],
            "monitoring": [],
        }

    metadata, _ = run_extractor(
        config, evidence, [("pharmacokinetic figures", pharmacology)]
    )
    assert len(metadata.pharmacokinetics) == 1
    entry = metadata.pharmacokinetics[0]
    assert entry.parameter == "active_life"
    assert entry.quantity.as_dict() == {"value": 14, "unit": "day"}

    record = {item["evidence_id"]: item for item in metadata.evidence}[
        entry.grounding.evidence_ids[0]
    ]
    assert record["kind"] == "fact"
    assert record["chunk_id"] == "parent-42", "a fact keeps its parent chunk"
    assert record["source_id"] == "wiki-tren"
    assert record["locator"]
    assert record["wiki_path"] == "steroids/trenbolone"
    assert "timestamp_start" not in record, "provenance is not null-padded across source types"


def test_the_extractor_is_never_given_the_audience_document():
    """PED.md cannot ground metadata, structurally.

    It is not passed to this stage at all, so there is no prompt for it to leak
    into and no Evidence object for a span to match against. The guard is the
    absence of a wire, not a sentence in a prompt that a future edit could drop.
    """
    from dmm.config import load_config
    import inspect

    config = load_config(Path("config/pipeline.yaml"))
    evidence = [chunk("x", MULTI_ESTER)]
    _, llm = run_extractor(config, evidence, [])

    assert llm.structured_prompts, "the extractor should have made its calls"
    for prompt in llm.structured_prompts:
        assert PED_PHRASE not in prompt
        assert "AUDIENCE CONTEXT" not in prompt
        assert "READER CONTEXT" not in prompt

    signature = inspect.signature(MetadataExtractor.extract)
    assert "ped_context" not in signature.parameters
    source = inspect.getsource(MetadataExtractor)
    assert "ped_context" not in source


def test_every_objective_retrieves_with_its_own_queries():
    from dmm.config import load_config

    config = load_config(Path("config/pipeline.yaml"))
    retriever = StubRetriever([chunk("x", MULTI_ESTER)])
    extractor = MetadataExtractor(ScriptedLLM([]), config, retriever=retriever)
    extractor.extract(drug="Trenbolone", aliases=["Trenbolone Acetate"])

    # Three configured objectives, then one per risk domain -- and the domains are
    # the point: every one of them is searched for every compound, or the
    # coverage claim the field makes is not true. It was four until schema 6
    # retired `lab_interference`, which is the objective that went.
    assert len(retriever.calls) == 3 + len(RISK_DOMAINS), "one retrieval per objective"
    identity, dosing, pharmacology = (
        set(queries) for queries, _ in retriever.calls[:3]
    )
    assert "Trenbolone hexahydrobenzylcarbonate" in identity
    assert "Trenbolone mg per week" in dosing
    assert "Trenbolone active life" in pharmacology
    # The catalog's ester-bearing alias is issued as a query in its own right.
    assert any("Trenbolone Acetate" in query for query in identity)
    for _, limit in retriever.calls:
        assert limit == int(config.get("metadata.retrieval_limit"))

    # Named after the domain, not after the compound alone. A generic search
    # returns whatever the passages happened to mention, which is the thing this
    # field exists not to be.
    domains = [set(queries) for queries, _ in retriever.calls[3:]]
    assert any("Trenbolone blood pressure" in queries for queries in domains)
    assert any("Trenbolone hepatotoxicity" in queries for queries in domains)
    assert any("Trenbolone sleep" in queries for queries in domains)
    # The assay-interference queries moved here from the retired
    # `lab_interference` objective. They are what makes the fact reachable at
    # all -- equipoise reached no assay passage without them -- so a domain pass
    # has to still be issuing them.
    assert any("Trenbolone immunoassay" in queries for queries in domains)
    assert any("Trenbolone cross reactivity" in queries for queries in domains)


def test_metadata_retrieval_does_not_touch_the_section_retrieval_settings():
    """The tuned values are read off the retriever and never overridden here.

    `span_reserve` and `max_items_per_source` were set by measurement, and a
    metadata path that quietly passed its own would undo that for every section
    in the report.
    """
    import inspect

    source = inspect.getsource(MetadataExtractor)
    for setting in (
        "span_reserve",
        "max_items_per_source",
        "fusion_mode",
        "chunk_size",
        "reused_evidence_penalty",
    ):
        assert setting not in source, f"metadata extraction must not set {setting}"


def test_queries_expand_over_the_compound_and_its_aliases():
    objective = POLICY.objectives[0]
    queries = expand_queries(objective, "Trenbolone", ["Tren", "Parabolan"], limit=200)
    assert "Trenbolone ester" in queries
    assert "Tren ester" in queries
    assert "Parabolan" in queries
    assert len(queries) == len(set(queries)), "queries are deduplicated"


def shipped_config():
    """The real configuration, so the real compound catalog backs locality.

    The `config` fixture points at a tmp workspace with no catalog, where the
    locality check correctly fails open -- which is the wrong environment to
    assert that it refuses anything.
    """
    from dmm.config import load_config

    return load_config(Path("config/pipeline.yaml"))


# -- reproducibility ----------------------------------------------------------
def test_every_metadata_pass_carries_the_configured_seed():
    """The third seed, beside the writer's and the organizer's.

    Measured on trenbolone across two runs of an identical configuration over the
    same corpus: nine grounded doses and three routes on one, three doses and no
    routes on the other. Every entry in both was grounded, so this is which of
    the evidence a pass chose to transcribe rather than a correctness difference
    — but a stage that moves that far between runs cannot be compared against
    itself, and twenty passes now share the lever.
    """
    from tests.test_claims import RecordingLLM

    config = shipped_config()
    config.data["generation"]["metadata_seed"] = 20260831
    llm = RecordingLLM()
    extractor = MetadataExtractor(
        llm, config, retriever=StubRetriever([chunk("x", MULTI_ESTER)])
    )
    extractor.extract(drug="trenbolone", aliases=["Tren"])

    assert llm.options, "the stage should have made its calls"
    assert len(llm.options) == 3 + len(RISK_DOMAINS), "identity, dosing, pharmacology, domains"
    assert {option["seed"] for option in llm.options} == {20260831}, "every pass, not just the first"

    config.data["generation"]["metadata_seed"] = None
    llm = RecordingLLM()
    MetadataExtractor(
        llm, config, retriever=StubRetriever([chunk("x", MULTI_ESTER)])
    ).extract(drug="trenbolone", aliases=["Tren"])
    assert {option["seed"] for option in llm.options} == {None}


def test_the_shipped_configuration_declares_all_three_seeds():
    """One lever per generative stage, all pinned, all in one block.

    Null was the shipped default until it became clear no comparison across
    runs is interpretable while it stays there: two identical trenbolone runs
    an hour apart produced nine grounded doses and three, or eight, eighteen
    and five dose candidates across three liothyronine runs. Pinned to an
    integer, a rerun is byte-identical, which is what makes a before/after
    measurement across a code change mean anything.
    """
    import yaml

    shipped = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "config" / "pipeline.yaml").read_text(
            encoding="utf-8"
        )
    )["generation"]
    for name in ("writer_seed", "organizer_seed", "metadata_seed"):
        assert name in shipped, f"{name} is not declared"
        assert isinstance(shipped[name], int), f"{name} should be pinned to an integer"


# -- risk domains -------------------------------------------------------------
# Not a field appended to a generic prompt. Every defined domain gets its own
# retrieval, named after the domain, and its own extraction pass -- because
# systematic coverage is the point of the field and "list the risks of this
# compound" returns whatever the retrieved passages happened to mention.
def domain_answer(concern: str, span: str):
    """A pass that proposes one concern, grounded on the span carrying it."""

    def answer(prompt: str) -> dict:
        return {
            "concerns": [
                {
                    "concern": concern,
                    "evidence_ids": [label_for(prompt, span)],
                    "supporting_spans": [span],
                }
            ]
        }

    return answer


HEMATOLOGIC = (
    "Trenbolone drives hematocrit up hard, and polycythemia is the thing that puts "
    "people in the donation chair every eight weeks."
)


def test_a_grounded_concern_puts_its_domain_in_the_frontmatter():
    metadata, _ = run_extractor(
        shipped_config(),
        [chunk("x", HEMATOLOGIC)],
        [("hematologic effects of", domain_answer("erythrocytosis", "polycythemia"))],
    )
    assert [item.domain for item in metadata.risk_domains] == ["hematologic"]
    domain = metadata.risk_domains[0]
    assert [concern.id for concern in domain.concerns] == ["erythrocytosis"]
    assert domain.grounding.evidence_ids, "a domain carries the refs of its concerns"

    block = metadata.frontmatter()["risk_domains"]
    assert block == [
        {
            "domain": "hematologic",
            "concerns": ["erythrocytosis"],
            "evidence_refs": domain.grounding.evidence_ids,
        }
    ]


def test_every_defined_domain_is_searched_whether_or_not_it_is_emitted():
    """The invariant, and the record that makes it checkable.

    Only positively supported domains reach the frontmatter. That is not the same
    as every domain having been explored, and the difference is exactly what a
    reader of an absent domain needs to know — so the search is recorded even
    when it finds nothing.
    """
    metadata, _ = run_extractor(
        shipped_config(),
        [chunk("x", HEMATOLOGIC)],
        [("hematologic effects of", domain_answer("erythrocytosis", "polycythemia"))],
    )
    coverage = {entry["domain"]: entry for entry in metadata.domain_coverage}
    assert set(coverage) == set(RISK_DOMAINS), "every domain, not only the ones with findings"
    assert all(entry["searched"] for entry in coverage.values())
    assert all(entry["queries"] > 0 for entry in coverage.values())

    assert coverage["hematologic"]["emitted"] is True
    assert coverage["hematologic"]["evidence_found"] == 1
    # Searched, and the corpus supported nothing. Distinguishable from a domain
    # that was never explored only because this record exists.
    assert coverage["renal"]["emitted"] is False
    assert coverage["renal"]["evidence_found"] == 0
    assert coverage["renal"]["retrieved"] > 0
    assert "renal" not in [item.domain for item in metadata.risk_domains]


def test_a_domain_the_corpus_does_not_support_is_absent_rather_than_empty():
    """An emitted domain always names a concern.

    A domain with no concern under it tells a reader nothing they can act on, and
    it is the exact shape a model's general knowledge of a drug class produces.
    """
    metadata, _ = run_extractor(
        shipped_config(),
        [chunk("x", "Trenbolone is an anabolic steroid used in bulking cycles.")],
        [("hematologic effects of", domain_answer("erythrocytosis", "anabolic steroid"))],
    )
    assert metadata.risk_domains == []
    assert metadata.rejected, "the refusal is recorded, not swallowed"


def test_a_concern_the_span_gives_to_another_compound_is_refused():
    """The same locality check routes and forms run, on the same evidence.

    A passage discussing a stack attributes most of its concerns to the other
    drugs in it, and this is the field where that matters most.
    """
    passage = (
        "Trenbolone is the base of the cycle. Nandrolone decanoate is what wrecks "
        "the lipid profile in most people who run it."
    )
    metadata, _ = run_extractor(
        shipped_config(),
        [chunk("x", passage)],
        [
            (
                "metabolic effects of",
                domain_answer(
                    "lipid_profile", "Nandrolone decanoate is what wrecks the lipid profile"
                ),
            )
        ],
    )
    assert metadata.risk_domains == []
    reasons = [item["reason"] for item in metadata.rejected]
    assert any("not to this compound" in reason for reason in reasons)


def test_a_domain_pass_is_asked_only_about_its_own_concerns():
    """The vocabulary is what makes the answer checkable rather than a sentence."""
    _, llm = run_extractor(shipped_config(), [chunk("x", HEMATOLOGIC)], [])
    prompts = [text for text in llm.structured_prompts if "hematologic effects of" in text]
    assert len(prompts) == 1
    prompt = prompts[0]
    assert "erythrocytosis" in prompt
    assert "hepatotoxicity" not in prompt, "one domain at a time"
    assert "never as" in prompt and "safe" in prompt


def test_the_endocrine_domain_can_carry_an_assay_interference():
    """The home `lab_interferences` was retired into, with its real evidence.

    That array fired on two of the ten schema-5 reports, both times `estradiol`
    with `unknown_direction`, and cost its own retrieval objective and a model
    call per report. The evidence behind it is real, so it moved to a concern
    under the domain whose pass already runs. These are the spans grounding
    actually accepted on the trenbolone and equipoise runs.

    This list is now the only home for the distinction -- `lab_interference_terms`
    went with the array in schema 6 -- so if the spellings are trimmed the fact
    stops being recordable and nothing else says so.
    """
    from dmm.generation.metadata_grounding import term_in

    concerns = POLICY.risk_domains["endocrine"].concerns
    assert "assay_interference" in concerns
    terms = concerns["assay_interference"]

    for span in (
        "These will count tren as estrogen. This will give you a false estrogen reading.",
        "there is cross-reactivity and roughly 0.1% will bind to trenbolone",
        "The assay used for testing estradiol will not give a false reading when using tren.",
        "Direct estradiol immunoassays are vulnerable to nonspecificity, reflecting "
        "steroid cross-reactivity",
        "shown to interfere with estradiol immunoassays in patients receiving conjugated "
        "equine estrogens",
    ):
        assert any(term_in(term, span) for term in terms), span

    # The distinction the array existed to draw, and the reason the spellings are
    # the reviewed list rather than anything about tests: a level the compound
    # genuinely raised is not the assay misreading it.
    assert not any(
        term_in(term, "estradiol is artificially elevated by the aromatizing compound")
        for term in terms
    ), "a real hormonal change must not read as an interference"


def test_a_quotation_stitched_across_an_ellipsis_becomes_two():
    """Measured: a span arrived as two sentences joined by " ... ".

    Both halves were really in the passage with two hundred characters between
    them, so the joined string quoted nothing — only `span_in`'s token fallback
    let it through. Splitting keeps both fragments, which are real evidence, and
    restores adjacency: a span is contiguous source text, and the rest of this
    module reads amounts and schedules out of one on that basis.
    """
    from dmm.generation.metadata_grounding import split_quotation

    assert split_quotation("first part ... second part") == ["first part", "second part"]
    assert split_quotation("one fragment") == ["one fragment"]
    assert split_quotation("a…b") == ["a", "b"]

    passage = (
        "Night sweats are the mechanism women on tamoxifen report. Some other material "
        "sits in between and says nothing about any of this at all. Night sweats are "
        "also the best documented complaint users describe."
    )
    terms, rejected = validate_term(
        {
            "concern": "night_sweats",
            "evidence_ids": ["E1"],
            "supporting_spans": [
                "Night sweats are the mechanism women on tamoxifen report. ... "
                "Night sweats are also the best documented complaint users describe."
            ],
        },
        by_label(chunk("E1", passage)),
        field="risk_domains.sleep",
        vocabulary=POLICY.risk_domains["sleep"].concerns,
        noun="concern",
    )
    assert rejected is None
    spans = terms[0].grounding.spans
    assert len(spans) == 2, "one entry per contiguous fragment"
    assert all(span.text in passage for span in spans), "each fragment is literally present"


def test_a_term_whose_quoted_span_does_not_write_it_is_refused():
    """Measured: `fluid_balance` published quoting a span about nitric oxide.

    The passage did mention fluid retention elsewhere, which is why the
    evidence-level check passed — but a reviewer opening the dossier is shown the
    span as the evidence for the concern, and that span was evidence for
    something else entirely.
    """
    passage = (
        "Trenbolone is known for fluid retention and rising blood pressure. Some "
        "progestins lower nitric oxide, the molecule blood vessel cells use to relax, "
        "so the vessels stiffen."
    )
    terms, rejected = validate_term(
        {
            "concern": "fluid_balance",
            "evidence_ids": ["E1"],
            "supporting_spans": [
                "Some progestins lower nitric oxide, the molecule blood vessel cells "
                "use to relax, so the vessels stiffen."
            ],
        },
        by_label(chunk("E1", passage)),
        field="risk_domains.renal",
        vocabulary=POLICY.risk_domains["renal"].concerns,
        noun="concern",
    )
    assert terms is None
    assert rejected["reason"] == "the evidence mentions this concern but no quoted span does"

    # Quoting the sentence that actually says it, the same concern is accepted.
    terms, rejected = validate_term(
        {
            "concern": "fluid_balance",
            "evidence_ids": ["E1"],
            "supporting_spans": ["Trenbolone is known for fluid retention"],
        },
        by_label(chunk("E1", passage)),
        field="risk_domains.renal",
        vocabulary=POLICY.risk_domains["renal"].concerns,
        noun="concern",
    )
    assert rejected is None
    assert [t.id for t in terms] == ["fluid_balance"]


def test_each_term_keeps_only_the_spans_that_write_it():
    """One entry may name two terms; the dossier should not blur their evidence."""
    passage = "It is taken orally as a tablet, and some people inject it intramuscularly."
    terms, rejected = validate_term(
        {
            "route": "oral/intramuscular",
            "evidence_ids": ["E1"],
            "supporting_spans": ["taken orally as a tablet", "inject it intramuscularly"],
        },
        by_label(chunk("E1", passage)),
        field="routes",
        vocabulary=POLICY.routes,
    )
    assert rejected is None
    by_id = {term.id: term for term in terms}
    assert set(by_id) == {"oral", "intramuscular"}
    assert [s.text for s in by_id["oral"].grounding.spans] == ["taken orally as a tablet"]
    assert [s.text for s in by_id["intramuscular"].grounding.spans] == ["inject it intramuscularly"]


# -- through a whole report --------------------------------------------------
def seed(workspace: Path) -> None:
    write_transcript(
        workspace / "transcripts",
        "esters",
        "Boldenone ester forms",
        [
            "Equipoise is boldenone undecylenate, and men run the undecylenate ester "
            "for long slow cycles because of how it releases.",
            "Boldenone acetate also exists and a few users prefer it, though it is far "
            "less common than the undecylenate.",
            "Boldenone is an anabolic steroid, and most people run an aromatase "
            "inhibitor with it because it does aromatize.",
        ],
        drugs=["boldenone"],
    )
    write_transcript(
        workspace / "transcripts",
        "dosing",
        "What people run",
        [
            "Most guys run 300 to 500 mg per week of boldenone undecylenate and stay "
            "there for the whole cycle.",
            "He is clear that this is a performance range and not a clinical dose.",
        ],
        drugs=["boldenone"],
    )
    write_transcript(
        workspace / "transcripts",
        "animal",
        "Toxicology work",
        [
            "In the renal toxicology work the rats received 5 mg/kg/day of boldenone "
            "for twelve weeks before the kidneys were examined.",
            "The tubular changes they found are the reason this keeps coming up.",
        ],
        drugs=["boldenone"],
    )


def report_llm() -> ScriptedLLM:
    """Scripts the section stages and the two metadata passes under test."""

    def identity(prompt: str) -> dict:
        esters = []
        for name, span in (("Undecylenate", "boldenone undecylenate"), ("Acetate", "Boldenone acetate")):
            if span in prompt:
                esters.append(ester(name, [label_for(prompt, span)], [span]))
        # One class the passage states of the compound and one it states of a
        # drug taken alongside it, both offered, so the assertions below are
        # about grounding separating them rather than about a scripted model
        # happening to offer only the good one.
        classes = []
        for value, span in (
            ("anabolic_androgenic_steroid", "Boldenone is an anabolic steroid"),
            ("aromatase_inhibitor", "run an aromatase inhibitor with it"),
        ):
            if span in prompt:
                classes.append(
                    {
                        "drug_class": value,
                        "evidence_ids": [label_for(prompt, span)],
                        "supporting_spans": [span],
                    }
                )
        return {"esters": esters, "routes": [], "forms": [], "drug_classes": classes}

    def dosing(prompt: str) -> dict:
        entries = []
        human = "300 to 500 mg per week"
        if human in prompt:
            entries.append(
                dose(
                    "performance_use_report",
                    [label_for(prompt, human)],
                    ["300 to 500 mg per week"],
                    dose={"min": 300, "max": 500, "unit": "mg"},
                    frequency={"count": 1, "period": "week"},
                    ester="undecylenate",
                )
            )
        # The extractor is deliberately made to try the animal dose as well, so
        # the assertion below is about grounding refusing it rather than about
        # a scripted model happening not to offer it. Matched on wording that
        # appears only in the transcript, never in the prompt's own rules.
        animal = "before the kidneys were examined"
        if animal in prompt:
            entries.append(
                dose(
                    "observational",
                    [label_for(prompt, animal)],
                    ["rats received 5 mg/kg/day"],
                    dose={"value": 5, "unit": "mg/kg"},
                    frequency={"count": 1, "period": "day"},
                )
            )
        return {"reported_dosing": entries}

    return ScriptedLLM(
        [
            ("general_queries", {"general_queries": ["boldenone esters"], "ped_context_queries": []}),
            ("additional_queries", {"gaps": [], "additional_queries": []}),
            ("identity metadata for", identity),
            ("reported human dose", dosing),
            ("subsections", {"subsections": []}),
        ],
        text_response="### Findings\n\nThe corpus describes boldenone undecylenate.",
    )


def build_report(config, embedder, workspace):
    seed(workspace)
    ingest(config, embedder)
    llm = report_llm()
    with open_retriever(config, embedder) as retriever:
        builder = ReportBuilder(
            config, retriever=retriever, llm=llm, embedder=embedder, log=lambda message: None
        )
        report = builder.build("boldenone", ["Equipoise"])
        paths = builder.write_outputs(report)
    # The stage swallows its own exceptions on purpose -- nine sections of
    # grounded prose are not worth discarding because one JSON response did not
    # arrive -- so a crash here renders a complete report with every structured
    # array empty. Without this line a `NameError` in the debug writer surfaced
    # as six separate tests disagreeing about esters, drug classes and coverage
    # artifacts, and none of them named the error.
    assert report.stats.get("metadata_error") is None, report.stats.get("metadata_error")
    return report, paths


def test_a_generated_report_carries_grounded_structured_metadata(config, embedder, workspace):
    report, _ = build_report(config, embedder, workspace)

    ids = {item.id for item in report.metadata.esters}
    assert ids == {"undecylenate", "acetate"}, (
        "both esters the corpus documents must appear, not only the one the prose used"
    )
    assert len(report.metadata.reported_dosing) == 1
    entry = report.metadata.reported_dosing[0]
    assert entry.context == "performance_use_report"
    assert entry.dose.as_dict() == {"min": 300, "max": 500, "unit": "mg"}
    assert entry.normalized.as_dict() == {"min": 300, "max": 500, "unit": "mg/week"}
    assert entry.ester == "undecylenate"


def test_the_drug_class_the_corpus_states_reaches_the_frontmatter(config, embedder, workspace):
    """And the class of the drug the same sentence says to run alongside does not.

    `drug_classes` was a declared placeholder that rendered `[]` for every
    compound. It is extracted in the identity pass now, and the failure it is
    most exposed to is the second half of this sentence: "most people run an
    aromatase inhibitor with it" is a class, is in the evidence, is in the same
    passage — and is about a different drug.
    """
    report, _ = build_report(config, embedder, workspace)

    assert [item.id for item in report.metadata.drug_classes] == ["anabolic_androgenic_steroid"]
    front, _ = report_frontmatter.read(report.markdown)
    assert front["drug_classes"] == ["anabolic_androgenic_steroid"]

    # A scripted LLM answers identically every time it is asked, so the repair
    # pass this rejection triggers proposes the same wrong claim again and is
    # refused again -- one or two occurrences is both a correct outcome; a
    # real model that read *why* it was refused might do better on the
    # second try, but must never be trusted more than the first.
    refused = [item for item in report.metadata.rejected if item["field"] == "drug_classes"]
    assert refused and all(item["value"] == "aromatase_inhibitor" for item in refused)
    assert all("not to this compound" in item["reason"] for item in refused)

    # And it cites the passage it came from, like everything else in the block.
    assert report.metadata.drug_classes[0].grounding.evidence_ids


def test_the_animal_dose_stays_evidence_and_never_becomes_metadata(config, embedder, workspace):
    report, _ = build_report(config, embedder, workspace)

    rendered = yaml.safe_load(report.markdown.split("---")[1])
    assert all("mg/kg" not in str(item) for item in rendered["reported_dosing"])
    assert all("5" != str(item.get("dose", {}).get("value")) for item in rendered["reported_dosing"])

    reasons = [item["reason"] for item in report.metadata.rejected]
    assert any("animal dosing" in reason for reason in reasons), (
        f"the refusal must be recorded and be the animal one, not {reasons}"
    )

    # And the passage itself is untouched: still retrieved, still available to
    # the sections that need it for a renal or toxicology discussion.
    retrieved = {
        item.text
        for result in report.sections
        for item in result.evidence
    }
    assert any("rats received 5 mg/kg/day" in text for text in retrieved), (
        "animal evidence must remain in the corpus and in the report's evidence"
    )


def test_the_frontmatter_parses_and_carries_every_key(config, embedder, workspace):
    report, paths = build_report(config, embedder, workspace)

    front, body = report_frontmatter.read(report.markdown)
    assert front["schema_version"] == 6
    assert front["name"] == "Boldenone"
    assert body.startswith("# Boldenone")
    for key in METADATA_FIELDS:
        if key == "primary_formulation":
            continue  # the one key that is omitted rather than emitted empty
        assert key in front, f"{key} must always be present"
    for key in ("reported_concentrations", "source_disagreements"):
        assert key not in front, "a key nothing fills is removed, not emitted empty"
    # This corpus says nothing about either, and an empty list is the answer.
    assert front["risk_domains"] == []
    assert "lab_interferences" not in front
    assert front["esters"][0]["evidence_refs"]

    on_disk, _ = report_frontmatter.read_file(paths["report"])
    assert on_disk == front


def test_the_dossier_resolves_every_evidence_reference(config, embedder, workspace):
    report, paths = build_report(config, embedder, workspace)
    dossier = json.loads(paths["dossier"].read_text(encoding="utf-8"))

    block = dossier["structured_metadata"]
    records = {item["evidence_id"]: item for item in block["evidence"]}
    assert records, "the metadata evidence set must be recorded"

    referenced = [
        reference
        for group in ("esters", "reported_dosing")
        for item in block["fields"][group]
        for reference in item["evidence_refs"]
    ]
    assert referenced
    for reference in referenced:
        record = records[reference]
        assert record["source_id"] and record["chunk_id"] and record["locator"]
        assert record["source_type"] == "transcript"
        assert record["source_sha256"]

    # Each item's quoted span is genuinely in the passage it points at.
    for group in ("esters", "reported_dosing"):
        for item in block["fields"][group]:
            for span in item["supporting_spans"]:
                carrier = records[span["evidence_id"]]
                haystack = f"{carrier['text']} {carrier.get('context', '')}"
                assert span["text"].lower() in haystack.lower()

    assert dossier["draft_sha256"] == report.sha256
    assert dossier["models"]["metadata"]


def test_metadata_can_be_switched_off(config, embedder, workspace):
    config.data["metadata"]["enabled"] = False
    report, _ = build_report(config, embedder, workspace)

    assert report.metadata.esters == []
    front, _ = report_frontmatter.read(report.markdown)
    assert front["esters"] == []
    assert front["schema_version"] == 6, "the contract does not change with the toggle"


def test_a_metadata_failure_does_not_cost_the_report(config, embedder, workspace):
    """One compound's frontmatter is not worth nine sections of grounded prose.

    The same isolation the bulk runner applies per compound, one level down: a
    bulk run must not acquire a new way to lose a day of generation.
    """
    seed(workspace)
    ingest(config, embedder)
    llm = report_llm()
    with open_retriever(config, embedder) as retriever:
        builder = ReportBuilder(
            config, retriever=retriever, llm=llm, embedder=embedder, log=lambda message: None
        )

        def explode(**kwargs):
            raise RuntimeError("ollama went away")

        builder.metadata_extractor.extract = explode
        report = builder.build("boldenone", ["Equipoise"])

    assert "## Overview" in report.markdown
    assert report.metadata.error.startswith("RuntimeError")
    assert report.stats["metadata_error"].startswith("RuntimeError")
    front, _ = report_frontmatter.read(report.markdown)
    assert front["esters"] == []


def test_the_metadata_debug_artifacts_distinguish_the_failure_modes(config, embedder, workspace):
    build_report(config, embedder, workspace)
    directory = config.resolve("debug.dir") / "boldenone" / "metadata"
    for name in (
        "retrieval_plan.json",
        "retrieval_results.json",
        "final_evidence.json",
        "metadata_raw.json",
        "metadata_grounded.json",
        "metadata_rejected.json",
        "risk_domain_coverage.json",
        "substance_vocabulary.json",
    ):
        assert (directory / name).is_file(), f"missing metadata debug artifact {name}"

    rejected = json.loads((directory / "metadata_rejected.json").read_text(encoding="utf-8"))
    assert rejected["rejected"], "a refused candidate is recorded, never swallowed"
    raw = json.loads((directory / "metadata_raw.json").read_text(encoding="utf-8"))
    assert "dosing" in raw, "what the extractor emitted is kept beside what survived"

    # The sixth failure mode, and the one the other five cannot express: was this
    # domain explored at all? An empty `risk_domains` block and a coverage record
    # showing sixteen searched domains is a report that looked and found nothing.
    coverage = json.loads((directory / "risk_domain_coverage.json").read_text(encoding="utf-8"))
    assert {entry["domain"] for entry in coverage["domains"]} == set(RISK_DOMAINS)
    assert all(entry["searched"] for entry in coverage["domains"])

    # And what "a different compound" meant on this run, so a refusal that reads
    # oddly is answered by reading the list rather than guessing at it.
    vocabulary = json.loads(
        (directory / "substance_vocabulary.json").read_text(encoding="utf-8")
    )
    assert isinstance(vocabulary["names"], list)


def test_no_metadata_stage_reads_the_generated_prose():
    """The writer's output is downstream content and cannot ground anything.

    Scraping the finished Markdown is the shortcut this design exists to avoid;
    it would find whichever ester the prose happened to mention and no others.
    """
    import ast
    import inspect
    from dmm.generation import metadata_extractor, metadata_grounding

    for module in (metadata_extractor, metadata_grounding):
        tree = ast.parse(inspect.getsource(module))
        imported = {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        } | {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        for forbidden in (
            "dmm.generation.section_writer",
            "dmm.generation.report_builder",
            "dmm.generation.claim_check",
        ):
            assert forbidden not in imported, (
                f"{module.__name__} must not import {forbidden}: the writer's output is "
                "generated content and cannot ground metadata"
            )
        names = {
            node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
        } | {
            node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
        }
        for forbidden in ("markdown", "WrittenSection", "prose", "section_markdown"):
            assert forbidden not in names, f"{module.__name__} must not read {forbidden}"


def test_a_structured_metadata_object_with_nothing_in_it_still_renders():
    front = StructuredMetadata().frontmatter()
    assert front["esters"] == []
    assert front["reported_dosing"] == []
    assert "primary_formulation" not in front, (
        "an optional object is omitted rather than emitted empty"
    )
    assert yaml.safe_load(report_frontmatter.render(front).split("---")[1]) == front


# -- repair ---------------------------------------------------------------
# The dominant rejection class once the marker vocabulary closed over an enum
# (see `pharmacology_schema`) is a citation that names the right thing and
# supports nothing -- the model picked "hematocrit" and cited a passage about
# injection frequency. A repair pass re-asks with the specific reason shown
# back, over the same evidence: the model can still get it right if a
# different, real citation for the same claim exists in what it was given.
def _monitoring_result(marker: str, evidence_id: str, span: str) -> dict:
    return {
        "pharmacokinetics": [],
        "monitoring": [
            {
                "marker": marker,
                "evidence_ids": [evidence_id],
                "supporting_spans": [span],
            }
        ],
    }


def test_a_repair_pass_recovers_an_item_the_first_pass_mis_cited():
    evidence = [
        chunk("E1", "The compound is typically injected intramuscularly once weekly."),
        chunk("E2", "Users should monitor hematocrit levels regularly while on this compound."),
    ]
    llm = ScriptedLLM(
        [
            # More specific marker checked first: only the repair prompt
            # contains it, since it is appended after the objective's own.
            (
                "REFUSED LAST TIME",
                _monitoring_result(
                    "hematocrit", "E2", "monitor hematocrit levels regularly"
                ),
            ),
            (
                "pharmacokinetic figures and the monitoring markers",
                _monitoring_result(
                    "hematocrit", "E1", "injected intramuscularly once weekly"
                ),
            ),
        ]
    )
    extractor = MetadataExtractor(llm, shipped_config(), retriever=StubRetriever(evidence))
    metadata = extractor.extract(drug="trenbolone", aliases=["Tren"])

    assert [item.marker for item in metadata.monitoring] == ["hematocrit"]
    assert metadata.monitoring[0].grounding.evidence_ids == ["E2"]
    assert metadata.repaired == 1

    # The first, wrong attempt is still on the record -- repair recovering a
    # claim does not erase that the model got it wrong once.
    first_attempt = [
        item
        for item in metadata.rejected
        if item["field"] == "monitoring" and item["evidence_ids"] == ["E1"]
    ]
    assert len(first_attempt) == 1
    assert "the marker is not in the cited evidence" in first_attempt[0]["reason"]


def test_a_repair_pass_that_repeats_the_same_mistake_is_not_trusted():
    """Repair reads the result through the same grounding as everything else.

    A model that answers identically -- or answers wrong a different way --
    on the second attempt gets refused a second time, not accepted because it
    tried again.
    """
    evidence = [chunk("E1", "The compound is typically injected intramuscularly once weekly.")]
    llm = ScriptedLLM(
        [
            (
                "pharmacokinetic figures and the monitoring markers",
                _monitoring_result(
                    "hematocrit", "E1", "injected intramuscularly once weekly"
                ),
            ),
        ]
    )
    extractor = MetadataExtractor(llm, shipped_config(), retriever=StubRetriever(evidence))
    metadata = extractor.extract(drug="trenbolone", aliases=["Tren"])

    assert metadata.monitoring == []
    assert metadata.repaired == 0
    rejected = [item for item in metadata.rejected if item["field"] == "monitoring"]
    assert len(rejected) == 2, "one rejection from the first pass, one from the repair pass"


def test_repair_is_off_when_disabled_in_configuration():
    evidence = [
        chunk("E1", "The compound is typically injected intramuscularly once weekly."),
        chunk("E2", "Users should monitor hematocrit levels regularly while on this compound."),
    ]
    llm = ScriptedLLM(
        [
            (
                "REFUSED LAST TIME",
                _monitoring_result(
                    "hematocrit", "E2", "monitor hematocrit levels regularly"
                ),
            ),
            (
                "pharmacokinetic figures and the monitoring markers",
                _monitoring_result(
                    "hematocrit", "E1", "injected intramuscularly once weekly"
                ),
            ),
        ]
    )
    config = shipped_config()
    config.data.setdefault("metadata", {})["repair"] = {"enabled": False}
    extractor = MetadataExtractor(llm, config, retriever=StubRetriever(evidence))
    metadata = extractor.extract(drug="trenbolone", aliases=["Tren"])

    assert metadata.monitoring == []
    assert metadata.repaired == 0
    assert "REFUSED LAST TIME" not in "".join(llm.structured_prompts), (
        "no repair call should have been made at all"
    )


def test_the_repair_prompt_carries_the_specific_rejection_reason():
    evidence = [chunk("E1", "The compound is typically injected intramuscularly once weekly.")]
    llm = ScriptedLLM(
        [
            (
                "pharmacokinetic figures and the monitoring markers",
                _monitoring_result(
                    "hematocrit", "E1", "injected intramuscularly once weekly"
                ),
            ),
        ]
    )
    extractor = MetadataExtractor(llm, shipped_config(), retriever=StubRetriever(evidence))
    extractor.extract(drug="trenbolone", aliases=["Tren"])

    repair_prompts = [p for p in llm.structured_prompts if "REFUSED LAST TIME" in p]
    assert repair_prompts, "the rejection should have triggered exactly one repair call"
    assert "'hematocrit'" in repair_prompts[0]
    assert "the marker is not in the cited evidence" in repair_prompts[0]


def test_a_first_pass_accepted_dose_survives_a_repair_call_on_a_different_dose():
    """The bug this guards against: a reader that replaces rather than
    accumulates would let a repair call silently erase everything the first
    pass got right, whenever the repair response does not happen to re-list
    it -- exactly what a real model, asked to fix one specific rejected item,
    is likely to do. `reported_dosing` carried 300 of the 499 rejections
    measured across the whole corpus, making it the highest-value reader to
    lock this down for specifically, beside the general coverage in the
    monitoring-marker repair tests above.
    """
    evidence = [
        chunk("E1", "The typical performance dose is 300 milligrams per week."),
        chunk("E2", "The compound is typically injected intramuscularly once weekly."),
        chunk("E3", "Users commonly report doses starting at 400 milligrams weekly."),
    ]

    def first_pass(prompt: str) -> dict:
        return {
            "reported_dosing": [
                {
                    "context": "performance_use_report",
                    "dose": {"value": 300, "unit": "mg"},
                    "frequency": {"count": 1, "period": "week"},
                    "evidence_ids": ["E1"],
                    "supporting_spans": ["performance dose is 300 milligrams per week"],
                },
                {
                    "context": "performance_use_report",
                    "dose": {"value": 400, "unit": "mg"},
                    "frequency": {"count": 1, "period": "week"},
                    "evidence_ids": ["E2"],
                    "supporting_spans": ["injected intramuscularly once weekly"],
                },
            ]
        }

    def repair_pass(prompt: str) -> dict:
        # Only answers for the item it was told was wrong -- a scripted stand-in
        # for a real model that does not perfectly re-derive an already-correct
        # answer it was not asked to reconsider.
        return {
            "reported_dosing": [
                {
                    "context": "performance_use_report",
                    "dose": {"value": 400, "unit": "mg"},
                    "frequency": {"count": 1, "period": "week"},
                    "evidence_ids": ["E3"],
                    "supporting_spans": ["starting at 400 milligrams weekly"],
                },
            ]
        }

    llm = ScriptedLLM(
        [
            ("REFUSED LAST TIME", repair_pass),
            ("extract every reported human dose", first_pass),
        ]
    )
    extractor = MetadataExtractor(llm, shipped_config(), retriever=StubRetriever(evidence))
    metadata = extractor.extract(drug="trenbolone", aliases=["Tren"])

    amounts = sorted(item.dose.value for item in metadata.reported_dosing)
    assert amounts == [300, 400], (
        "the first pass's good dose must survive the repair call, and the "
        "repaired dose must be added beside it, not in place of it"
    )
    assert metadata.repaired == 1


# -- what a risk-domain pass reads --------------------------------------------
#
# The sixteen domain prompts were the largest single block of prefill in a
# report: 45 evidence items and 12 KB of hydration each, sixteen times per
# compound, for answers that are a handful of concerns. They read a narrower
# window than the four recall-critical objectives now, and these pin the
# asymmetry -- because narrowing the wrong pass is how an ester or a dose
# stops being retrievable.
def _domain_prompt_sizes(config, evidence, routes=()):
    """Every prompt the extractor built, split by whether it is a domain pass."""
    _, llm = run_extractor(config, evidence, routes)
    domain, other = [], []
    for prompt in llm.structured_prompts:
        marker = "concerns these passages attribute to"
        (domain if marker in prompt else other).append(prompt)
    return domain, other


def test_a_risk_domain_pass_reads_a_narrower_window_than_a_dosing_pass():
    from dmm.config import load_config

    config = load_config(Path("config/pipeline.yaml"))
    extractor = MetadataExtractor(ScriptedLLM([]), config, retriever=object())
    assert extractor.domain_evidence_limit < int(config.get("metadata.pass_evidence_limit"))
    assert extractor.domain_evidence_limit == int(
        config.get("metadata.risk_domains.pass_evidence_limit")
    )


def test_the_domain_hydration_budget_moves_on_its_own():
    """Separate from `metadata.hydration.*`, because the two answer different
    questions of a passage: a figure often sits *beside* the retrieved sentence,
    while a domain concern is normally written inside it."""
    from dmm.config import load_config

    config = load_config(Path("config/pipeline.yaml"))
    extractor = MetadataExtractor(ScriptedLLM([]), config, retriever=object())
    chars, budget = extractor.domain_hydration
    assert budget == int(config.get("metadata.risk_domains.hydration.context_budget"))
    assert budget < int(config.get("metadata.hydration.context_budget"))
    assert chars == int(config.get("metadata.risk_domains.hydration.context_chars"))


def test_narrowing_the_domain_window_leaves_the_other_objectives_alone():
    """The failure this prevents is a shared budget: identity and dosing are the
    passes where a miss is unrecoverable, and they must not shrink because the
    domain passes did."""
    from dmm.config import load_config

    config = load_config(Path("config/pipeline.yaml"))
    evidence = [chunk(f"x{index}", MULTI_ESTER) for index in range(60)]
    domain, other = _domain_prompt_sizes(config, evidence)
    assert domain and other
    # Every domain prompt renders fewer evidence blocks than every other pass.
    def blocks(prompt: str) -> int:
        return len(re.findall(r"^\[E\d+\]", prompt, flags=re.MULTILINE))

    assert max(blocks(prompt) for prompt in domain) <= int(
        config.get("metadata.risk_domains.pass_evidence_limit")
    )
    assert max(blocks(prompt) for prompt in other) > int(
        config.get("metadata.risk_domains.pass_evidence_limit")
    )


def test_a_domain_pass_names_its_domain_for_the_graph_and_others_do_not():
    """The graph channel is a risk-domain feature. A section's retrieval, and the
    four other metadata objectives, must be exactly what they were."""
    from dmm.config import load_config

    config = load_config(Path("config/pipeline.yaml"))
    config.data.setdefault("metadata", {}).setdefault("risk_domains", {}).setdefault(
        "graph", {}
    )["enabled"] = True
    retriever = StubRetriever([chunk("x", MULTI_ESTER)])
    MetadataExtractor(ScriptedLLM([]), config, retriever=retriever).extract(
        drug="Trenbolone", aliases=[]
    )
    assert retriever.graph_domains[:3] == ["", "", ""], "the three objectives name no domain"
    named = [domain for domain in retriever.graph_domains if domain]
    assert set(named) <= set(RISK_DOMAINS)
    assert len(named) == len(RISK_DOMAINS)


def test_the_graph_channel_is_off_unless_it_is_asked_for():
    """Measured off rather than assumed off: on the current corpus it displaced
    a cited passage and rescued none. Shipping it on would be a change nobody
    measured."""
    from dmm.config import load_config

    config = load_config(Path("config/pipeline.yaml"))
    assert config.get("metadata.risk_domains.graph.enabled") is False
    retriever = StubRetriever([chunk("x", MULTI_ESTER)])
    MetadataExtractor(ScriptedLLM([]), config, retriever=retriever).extract(
        drug="Trenbolone", aliases=[]
    )
    assert set(retriever.graph_domains) == {""}


MASTERON_BASE = (
    "**Compound Ester**: **Drostanolone** (**Masteron**) **Base**. Drostanolone "
    "(Masteron) Base is a compound ester of Drostanolone (Masteron)."
)


def test_a_base_is_refused_even_though_the_source_files_it_under_ester():
    """A base is the unesterified compound, which is the opposite of an ester.

    `masteron` shipped with `base` in `esters[]` because a wiki table writes it
    under a "Compound Ester" column and the spans quote that word for word, so
    every grounding gate passed it: the claim is faithfully copied and still
    false. This is the one place a structured field has to contradict a source
    rather than preserve what it says, because `esters[]` is a consumer contract
    and a base is not a member of it.
    """
    evidence = by_label(chunk("E1", MASTERON_BASE))
    result, rejected = validate_ester(
        ester("Base", ["E1"], ["Drostanolone** (**Masteron**) **Base"]),
        evidence,
        policy=POLICY,
        parent_terms=["drostanolone", "masteron"],
    )
    assert result is None
    assert rejected is not None, "refusing silently would hide the decision"
    assert "not an ester" in rejected["reason"]


def test_undecylinate_is_the_same_ester_as_undecylenate():
    """`boldenone` shipped listing both, so one ester appeared twice.

    A misspelling by one letter, which is exactly the case
    `normalize_ester_id` refuses to guess at -- one letter also separates two
    real esters. The variant table is the only sanctioned way to say two
    spellings are one entity, and this says it.
    """
    evidence = by_label(chunk("E1", UNDECYLENATE))
    result, rejected = validate_ester(
        ester("Undecylinate", ["E1"], ["undecylenate ester"]),
        evidence,
        policy=POLICY,
        parent_terms=["boldenone", "equipoise"],
    )
    assert rejected is None
    assert result.id == "undecylenate", "must fold onto the canonical id, not add a second"

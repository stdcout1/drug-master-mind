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
    Frequency,
    Quantity,
    StructuredMetadata,
    load_policy,
    read_quantity,
    weekly_amount,
)
from dmm.generation.metadata_extractor import MetadataExtractor, expand_queries
from dmm.generation.metadata_grounding import (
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
    came from is about rats.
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


def test_a_figure_the_source_spelled_as_a_fraction_is_still_refused():
    """"Half a milligram" does not ground `0.5`, and that is the right answer.

    `numeric_values` reads word-numbers, but not "half" — and it must not learn
    to, because this corpus says "half-life" on nearly every page and `0.5` would
    then be groundable almost anywhere. So a dose written as a fraction in words
    is refused rather than published on a number nobody wrote. A real limitation,
    recorded rather than papered over.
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
    assert report is None
    assert rejected["reason"] == "numbers not in the quoted span: 0.5"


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


def test_a_dose_with_no_evidence_of_a_human_population_is_left_out():
    """"Unclear" is a rejection, not a coin flip."""
    evidence = by_label(
        chunk("E1", "The compound was administered at 40 mg per day throughout the study period.")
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
    assert report is None
    assert rejected["reason"] == "no evidence that this dose describes humans"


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
    assert report is None
    assert "separate amounts in mg" in rejected["reason"]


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


def test_a_per_weight_span_recorded_as_an_absolute_amount_is_refused():
    """Measured, and the largest error this feature has produced.

    The span "one milligram per one pound of body weight" was recorded as `1 mg`
    weekly. For a 200-pound reader the source said 200 mg and the report said 1
    — wrong by a factor of the reader's own body weight, which is far worse than
    saying nothing. The unit is not inferred, because that means guessing
    between `mg/lb` and `mg/kg`; the entry is refused and the reason recorded.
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
    assert report is None
    assert "per unit of body weight" in rejected["reason"]

    # Recorded with the per-weight unit, the same span is accepted.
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
    marker, rejected = validate_marker(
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
    assert marker.as_frontmatter() == {
        "marker": "hematocrit",
        "category": "hematology",
        "relevance": "high",
        "evidence_refs": ["E1"],
    }


def test_a_marker_the_evidence_does_not_mention_is_rejected():
    evidence = by_label(chunk("E1", "Hematocrit climbs on this compound and needs watching."))
    marker, rejected = validate_marker(
        {
            "marker": "prolactin",
            "evidence_ids": ["E1"],
            "supporting_spans": ["Hematocrit climbs on this compound"],
        },
        evidence,
        policy=POLICY,
    )
    assert marker is None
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

    def retrieve(self, queries, *, aliases=(), limit=None, demote=()):
        self.calls.append((tuple(queries), limit))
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

    assert len(retriever.calls) == 3, "one retrieval per objective"
    identity, dosing, pharmacology = (set(queries) for queries, _ in retriever.calls)
    assert "Trenbolone hexahydrobenzylcarbonate" in identity
    assert "Trenbolone mg per week" in dosing
    assert "Trenbolone active life" in pharmacology
    # The catalog's ester-bearing alias is issued as a query in its own right.
    assert any("Trenbolone Acetate" in query for query in identity)
    for _, limit in retriever.calls:
        assert limit == int(config.get("metadata.retrieval_limit"))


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

    refused = [item for item in report.metadata.rejected if item["field"] == "drug_classes"]
    assert [item["value"] for item in refused] == ["aromatase_inhibitor"]
    assert "not to this compound" in refused[0]["reason"]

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
    assert front["schema_version"] == 4
    assert front["name"] == "Boldenone"
    assert body.startswith("# Boldenone")
    for key in ("esters", "reported_dosing", "routes", "forms", "pharmacokinetics", "monitoring"):
        assert key in front, f"{key} must always be present"
    for key in ("reported_concentrations", "risk_domains", "lab_interferences", "source_disagreements"):
        assert front[key] == [], "an unpopulated field is an empty list, never a placeholder"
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
    assert front["schema_version"] == 4, "the contract does not change with the toggle"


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
    ):
        assert (directory / name).is_file(), f"missing metadata debug artifact {name}"

    rejected = json.loads((directory / "metadata_rejected.json").read_text(encoding="utf-8"))
    assert rejected["rejected"], "a refused candidate is recorded, never swallowed"
    raw = json.loads((directory / "metadata_raw.json").read_text(encoding="utf-8"))
    assert "dosing" in raw, "what the extractor emitted is kept beside what survived"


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

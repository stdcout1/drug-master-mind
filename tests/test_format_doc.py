"""FORMAT.md is a contract, so it is checked like one.

The document tells a consumer that `context` has exactly eight values and that
it is safe to switch on them exhaustively. That promise is only worth anything
if the document cannot quietly fall behind the code, and a vocabulary is exactly
the kind of thing that grows in one place and is forgotten in the other.

So the lists in FORMAT.md are read back out of the file and compared against
what they claim to describe. A test failure here means one of two edits was made
without the other, and the fix is whichever one is missing -- not the assertion.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from dmm.generation.metadata import (
    DOSE_CONTEXTS,
    DOSE_UNITS,
    DURATION_UNITS,
    FREQUENCY_PERIODS,
    METADATA_FIELDS,
    PK_PARAMETERS,
    PK_UNITS,
    RISK_DOMAINS,
    UNPOPULATED_FIELDS,
    load_policy,
)
from dmm.generation.report_builder import REPORT_SCHEMA_VERSION
from dmm.retrieval.hybrid_retriever import TYPE_PROVENANCE, Evidence

ROOT = Path(__file__).resolve().parents[1]
FORMAT = (ROOT / "FORMAT.md").read_text(encoding="utf-8")
POLICY = load_policy(ROOT / "config" / "metadata_objectives.yaml")


def words_in_block(after: str) -> set[str]:
    """The whitespace-separated tokens of the first fenced block after a marker."""
    start = FORMAT.index(after)
    block = re.search(r"```\n(.*?)```", FORMAT[start:], re.S)
    assert block, f"no fenced block follows {after!r}"
    return set(block.group(1).split())


def cells(header: str, column: int | None = 0) -> set[str]:
    """Backtick-quoted values from the table after ``header``.

    One column by default; ``None`` reads every column, which is what a table
    laid out as absolute-versus-per-body-weight needs.
    """
    start = FORMAT.index(header)
    rows: set[str] = set()
    for line in FORMAT[start:].splitlines()[1:]:
        if not line.startswith("|"):
            if rows:
                break
            continue
        parts = [part.strip() for part in line.strip("|").split("|")]
        wanted = parts if column is None else parts[column : column + 1]
        for part in wanted:
            rows.update(re.findall(r"`([^`]+)`", part))
    return rows


# -- closed vocabularies: the ones a consumer is told it may switch on ---------
def test_the_eight_dose_contexts_are_documented_exactly():
    documented = cells("#### `context` — closed vocabulary, exactly eight values")
    assert documented == set(DOSE_CONTEXTS)
    assert len(DOSE_CONTEXTS) == 8

    # And the promise that no animal context exists is checked against the code,
    # not against the sentence that makes it.
    forbidden = {"veterinary", "animal_study", "animal_experiment", "animal"}
    assert not forbidden & set(DOSE_CONTEXTS)


def test_the_dose_units_are_documented_exactly():
    documented = cells("| absolute | per body weight | by volume |", column=None)
    assert documented == set(DOSE_UNITS)
    assert len(DOSE_UNITS) == 14


def test_the_frequency_and_duration_vocabularies_are_documented_exactly():
    assert set(FREQUENCY_PERIODS) == {"day", "week"}
    assert "`day`, `week`" in FORMAT, "the two frequency periods are named verbatim"
    assert set(DURATION_UNITS) == {"day", "week", "month"}
    assert "`day`, `week`, `month`" in FORMAT


def test_the_pharmacokinetic_vocabularies_are_documented_exactly():
    assert words_in_block("`parameter` is from `PK_PARAMETERS`") == set(PK_PARAMETERS)
    assert words_in_block("`unit` is from `PK_UNITS`") == set(PK_UNITS)


def test_the_risk_vocabulary_is_documented_exactly():
    assert words_in_block("`RISK_DOMAINS` (16)") == set(RISK_DOMAINS)
    assert len(RISK_DOMAINS) == 16

    # The line the whole feature turns on: a marker is not a domain. These are
    # marker categories, they are documented as such in 6.7, and a reader must
    # not find them in both lists.
    assert not {"lipids", "glucose_metabolism", "inflammation", "hematology"} & set(RISK_DOMAINS)


def test_every_risk_domain_is_actually_searched_for():
    """A domain with no queries of its own is a domain nothing explores.

    The field's invariant is that every defined domain was explicitly searched,
    and it is only true if every one of them has a query list. `load_policy`
    skips a domain that has none, so a missing block here is a domain silently
    dropped from coverage rather than a configuration error somebody notices.
    """
    for domain in RISK_DOMAINS:
        spec = POLICY.risk_domains.get(domain)
        assert spec is not None, f"{domain} has no retrieval objectives"
        assert spec.queries, f"{domain} has no queries"
        assert spec.concerns, f"{domain} has no concern vocabulary"
        for concern, spellings in spec.concerns.items():
            assert spellings, f"{domain}.{concern} has no spellings"


def test_no_risk_concern_is_a_marker_or_a_domain():
    """Three vocabularies, three granularities, and they must not blur.

    A marker belongs under `monitoring`; a body system is a domain; a concern is
    the thing in between. Sharing an id across two of them is how a frontend ends
    up rendering the same fact in two places under two meanings.
    """
    concerns = {
        concern for spec in POLICY.risk_domains.values() for concern in spec.concerns
    }
    assert not concerns & set(POLICY.markers)
    assert not concerns & set(RISK_DOMAINS)


def test_every_metadata_field_is_described():
    """All eight keys are named, and nothing is declared without an extractor."""
    described = cells("| key | type | always present | populated |")
    assert described == set(METADATA_FIELDS)
    assert len(METADATA_FIELDS) == 8
    assert UNPOPULATED_FIELDS == (), "schema 6 declares nothing it does not fill"


def test_the_removed_keys_are_documented_as_removed():
    """A key that disappears is the change a consumer has to be told about.

    The first two were empty in every v4 document ever written, so nothing that
    read them lost data — but a parser modelling the v4 block needs to know they
    are gone rather than merely absent from one report.

    `lab_interferences` is the harder case and the reason this test takes a list:
    it was genuinely populated on two v5 reports, so a consumer that read it was
    reading something real and has to be told the field is gone rather than
    silently empty. Where the fact went is documented with it.
    """
    for name in ("reported_concentrations", "source_disagreements", "lab_interferences"):
        assert name not in METADATA_FIELDS
        assert f"`{name}`" in FORMAT, f"{name} is removed without being documented"
    assert "**removed**" in FORMAT


# -- open vocabularies: documented as a snapshot, and told to be treated so ----
def test_the_open_vocabularies_match_the_configuration():
    assert words_in_block("and **may gain members**") == set(POLICY.routes)
    assert words_in_block("under `drug_classes:`") == set(POLICY.drug_classes)
    assert words_in_block("Same growth rule as routes.") == set(POLICY.forms)
    assert words_in_block("without corroboration (from") == set(POLICY.ester_vocabulary)
    assert words_in_block("The 47 currently recognised:") == set(POLICY.markers)
    assert words_in_block("`marker_categories:` in the same file") == set(
        POLICY.marker_categories.values()
    )


def test_the_marker_count_in_the_prose_is_the_real_one():
    """A number written into a sentence is the first thing to go stale."""
    assert f"The {len(POLICY.markers)} currently recognised" in FORMAT


# -- the rest of the file -----------------------------------------------------
def test_the_nine_sections_are_documented_with_their_ids():
    sections = yaml.safe_load(
        (ROOT / "config" / "report_sections.yaml").read_text(encoding="utf-8")
    )["sections"]
    documented = cells("| id | heading |")
    assert documented == {section["id"] for section in sections}
    for section in sections:
        assert section["heading"] in FORMAT, f"heading {section['heading']!r} is not documented"


def test_the_source_type_specific_provenance_keys_are_documented():
    for source_type, keys in TYPE_PROVENANCE.items():
        assert f"`{source_type}`" in FORMAT
        for key in keys:
            assert f"`{key}`" in FORMAT, f"{source_type}.{key} is not documented"


def test_the_documented_schema_version_is_the_one_reports_carry():
    assert f"| {REPORT_SCHEMA_VERSION} | all of the above" in FORMAT


def test_the_always_present_provenance_keys_are_the_ones_the_code_emits():
    """FORMAT.md promises a set of keys on every provenance record.

    Nothing checked that promise: the type-specific table was tested and the
    always-present block was not, so `chunk_id` sat on all 172,713 records in
    the corpus while the contract omitted it. A consumer reading only the doc
    would not know it could resolve a fact to its parent chunk.

    Built from a real `Evidence`, not a constant, so the doc is compared against
    what a consumer actually receives.
    """
    emitted = set(
        Evidence(
            doc_id="d1",
            kind="chunk",
            text="text",
            payload={"source_type": "wiki", "source_id": "s1"},
            label="E1",
        ).provenance()
    )
    documented = words_in_block("Every provenance record carries these keys, always:")

    assert emitted - documented == set(), "emitted but undocumented"
    assert documented - emitted == set(), "documented but not emitted"

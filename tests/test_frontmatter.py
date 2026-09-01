"""The report frontmatter contract.

The consumer of this contract is not in this repository, which is exactly why
these tests exist: nothing downstream will fail loudly if a key changes shape,
it will just render the wrong thing. So the guarantees are pinned here.

Two of them matter more than the rest. Every schema-3 report already on disk has
to keep parsing, because there are hundreds of them and a schema bump that
required regenerating the corpus first would mean the application is broken
until a day of GPU has been spent. And an empty array has to stay an empty
array: `esters: []` is the honest answer for metformin, and the moment something
helpfully substitutes `"none"` or `"n/a"` a frontend starts rendering an ester
panel for a biguanide.
"""

from __future__ import annotations

import yaml

from dmm import report_frontmatter
from dmm.generation.metadata import METADATA_FIELDS, UNPOPULATED_FIELDS
from dmm.generation.report_builder import REPORT_SCHEMA_VERSION

SCHEMA_3 = """---
schema_version: 3
name: "Equipoise"
generic_name: "equipoise"
aliases: []
drug_classes: []
cas_number: ""
atc_code: ""
---

# Equipoise

## Overview

Equipoise is boldenone undecylenate.
"""

SCHEMA_4 = """---
schema_version: 4
name: Equipoise
generic_name: boldenone
aliases:
- EQ
drug_classes: []
cas_number: ''
atc_code: ''
routes:
- intramuscular
forms:
- injectable_oil
esters:
- id: undecylenate
  name: Undecylenate
  compound_name: Boldenone undecylenate
  aliases: []
  evidence_refs:
  - E12
reported_dosing:
- context: performance_use_report
  reported_text: 300 to 500 mg per week
  dose:
    min: 300
    max: 500
    unit: mg
  frequency:
    count: 1
    period: week
  normalized:
    amount_per_week:
      min: 300
      max: 500
      unit: mg/week
      derived: true
  evidence_refs:
  - E19
pharmacokinetics: []
monitoring: []
reported_concentrations: []
risk_domains: []
lab_interferences: []
source_disagreements: []
---

# Equipoise

## Overview

Equipoise is boldenone undecylenate.
"""


SCHEMA_5 = """---
schema_version: 5
name: Equipoise
generic_name: boldenone
aliases:
- EQ
drug_classes:
- anabolic_androgenic_steroid
cas_number: ''
atc_code: ''
routes:
- intramuscular
forms:
- injectable_oil
esters:
- id: undecylenate
  name: Undecylenate
  compound_name: Boldenone undecylenate
  aliases: []
  evidence_refs:
  - E12
reported_dosing: []
pharmacokinetics: []
monitoring: []
risk_domains:
- domain: hematologic
  concerns:
  - erythrocytosis
  evidence_refs:
  - E31
lab_interferences:
- marker: testosterone
  direction: falsely_high
  assay: immunoassay
  evidence_refs:
  - E44
---

# Equipoise

## Overview

Equipoise is boldenone undecylenate.
"""


def test_a_schema_3_report_still_parses():
    """Hundreds of these exist. None of them may need regenerating first."""
    front, body = report_frontmatter.read(SCHEMA_3)
    assert front["schema_version"] == 3
    assert front["name"] == "Equipoise"
    assert front["generic_name"] == "equipoise"
    assert body.startswith("# Equipoise")


def test_a_schema_3_report_reads_back_with_empty_structured_fields():
    """Absent is read as empty, so a consumer never branches on the version.

    "This document records no ester metadata" and "this compound has no esters"
    are different statements, and the first is the only one an empty list here
    ever makes.
    """
    front, _ = report_frontmatter.read(SCHEMA_3)
    for field in METADATA_FIELDS:
        assert field in front, f"{field} must be readable from a schema-3 document"
    assert front["esters"] == []
    assert front["reported_dosing"] == []
    assert front["primary_formulation"] == {}


def test_a_schema_4_report_round_trips():
    front, body = report_frontmatter.read(SCHEMA_4)
    assert front["schema_version"] == 4
    assert [item["id"] for item in front["esters"]] == ["undecylenate"]
    entry = front["reported_dosing"][0]
    assert entry["context"] == "performance_use_report"
    assert entry["dose"] == {"min": 300, "max": 500, "unit": "mg"}
    assert entry["normalized"]["amount_per_week"]["derived"] is True
    assert entry["evidence_refs"] == ["E19"]
    assert body.startswith("# Equipoise")


def test_the_reported_and_the_derived_figures_stay_distinguishable():
    """A frontend must be able to show one without implying a source wrote the other."""
    front, _ = report_frontmatter.read(SCHEMA_4)
    entry = front["reported_dosing"][0]
    assert "normalized" not in entry["dose"]
    assert entry["normalized"]["amount_per_week"]["unit"] == "mg/week"
    assert entry["dose"]["unit"] == "mg"


def test_the_current_schema_version_is_five():
    assert REPORT_SCHEMA_VERSION == 5


def test_nothing_is_declared_without_an_extractor_behind_it():
    """The list that used to hold four names and now holds none.

    Kept as a constant rather than deleted: the next field declared ahead of its
    extractor belongs here, where `frontmatter()` and FORMAT.md both read it,
    rather than in a comment somebody has to notice.
    """
    assert UNPOPULATED_FIELDS == ()
    front, _ = report_frontmatter.read(SCHEMA_5)
    for field in METADATA_FIELDS:
        assert field in front


def test_a_schema_5_report_carries_the_two_fields_that_were_placeholders():
    front, _ = report_frontmatter.read(SCHEMA_5)
    assert front["risk_domains"] == [
        {"domain": "hematologic", "concerns": ["erythrocytosis"], "evidence_refs": ["E31"]}
    ]
    assert front["lab_interferences"][0]["direction"] == "falsely_high"
    assert front["lab_interferences"][0]["assay"] == "immunoassay"


def test_the_two_removed_keys_survive_in_a_v4_document():
    """23 of the 25 reports on disk are v4 and keep their dead keys until item 7.

    `normalize()` carries an unrecognised key through rather than dropping it, so
    a v4 document reads back complete under a v5 reader -- which is what makes
    the removal safe to ship before anything is regenerated.
    """
    front, _ = report_frontmatter.read(SCHEMA_4)
    assert front["schema_version"] == 4
    assert front["reported_concentrations"] == []
    assert front["source_disagreements"] == []
    # And they are filled in for nobody: a v5 document does not gain them back.
    front, _ = report_frontmatter.read(SCHEMA_5)
    assert "reported_concentrations" not in front
    assert "source_disagreements" not in front


def test_rendering_survives_a_name_that_needs_quoting():
    """The hand-built block this replaced produced invalid YAML for these.

    A quotation mark in a name broke the document outright, and a generic_name
    of `no` or `on` read back as a boolean under YAML's older rules.
    """
    for name, generic in (('Anadrol "A50"', "oxymetholone"), ("NO-Xplode", "no"), ("On", "on")):
        block = report_frontmatter.render(
            {"schema_version": 4, "name": name, "generic_name": generic, "aliases": []}
        )
        parsed = yaml.safe_load(block.split("---")[1])
        assert parsed["name"] == name
        assert parsed["generic_name"] == generic
        assert isinstance(parsed["generic_name"], str)


def test_a_document_with_no_frontmatter_is_not_an_error():
    front, body = report_frontmatter.read("# Hand-authored draft\n\nSome prose.\n")
    assert front["schema_version"] == 0
    assert front["esters"] == []
    assert body.startswith("# Hand-authored draft")


def test_unknown_keys_from_a_future_schema_are_carried_through():
    document = "---\nschema_version: 6\nname: X\nnew_field: [1, 2]\n---\n\n# X\n"
    front, _ = report_frontmatter.read(document)
    assert front["new_field"] == [1, 2]
    assert front["esters"] == [], "the reader still fills in what it knows about"

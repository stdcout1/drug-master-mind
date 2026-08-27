"""Catalog sanitisation: commerce stripped, knowledge preserved.

The risk this suite guards is asymmetric. Leaking vendor copy into the corpus
turns advertising into retrievable "evidence"; over-filtering silently deletes
pharmacology and nobody notices. Both directions are tested.
"""

from __future__ import annotations

import json

import pytest

from dmm.catalog import (
    CatalogRecord,
    build_from_file,
    clean_list,
    clean_text,
    parse_raw,
    sanitize,
    scrub_image_notes,
    write_outputs,
)

RAW = """
[{"id":"cx-1","slug":"trenbolone","name":"Trenbolone","category":"Anabolic Steroids",
  "subcategory":"19-Nortestosterone Derivatives","aliases":["Tren","Parabolan"],
  "attributes":["Injectable"],"use":"Potent AAS.","mechanism":"High AR affinity.",
  "sideEffects":"Severe HDL suppression.","dosage":"30-75 mg/week. ","notes":"",
  "outlets":[{"outlet":"o","url":"https://vendor.example/product?coupon=1MIN"}],
  "price":"$49.99","priceSize":"5 mg","imageCredit":"Someone / CC BY-SA",
  "imageCreditHref":"https://commons.wikimedia.org/x","structure":"structures/tren.png",
  "form":"","variantOf":""},
 {"id":"cx-2","slug":"selank","name":"Selank","category":"Peptides","subcategory":"Nootropic",
  "aliases":[],"attributes":[],"use":"Anxiolytic.","mechanism":"Tuftsin analogue.",
  "sideEffects":"NA.","dosage":"NA","notes":"No listing found on umbrellalabs.is either, so no structure image is set.",
  "outlets":[],"price":"","structure":"structures/selank.png","form":"","variantOf":""},
 {"id":"cx-3","slug":"selank-aerosol-kit","name":"Selank Aerosol Kit","category":"Peptides",
  "subcategory":"Nootropic","aliases":[],"attributes":["Aerosol Spray"],
  "use":"The intranasal kit.","mechanism":"Same as parent.","sideEffects":"","dosage":"",
  "notes":"","outlets":[],"form":"aerosol spray","variantOf":"cx-2"},
 {"id":"cx-4","slug":"flmodafinil","name":"Flmodafinil","category":"Nootropics","subcategory":"Eugeroics",
  "aliases":["CRL-40,940","Lauflumide"],"attributes":[],"use":"Wakefulness.",
  "mechanism":"DAT inhibitor.","sideEffects":"Insomnia.","dosage":"50-200mg.","notes":"",
  "outlets":[],"form":"","variantOf":""},
 {"id":"cx-5","slug":"alpha-lipoic-acid","name":"Alpha Lipoic Acid","category":"OTC Supplements",
  "subcategory":"Antioxidants","aliases":["ALA"],"attributes":[],"use":"Antioxidant.",
  "mechanism":"Mitochondrial cofactor.","sideEffects":"GI upset.","dosage":"600mg.","notes":"",
  "outlets":[],"form":"","variantOf":""},
 {"id":"cx-6","slug":"flax-seed-oil","name":"Flax Seed Oil","category":"OTC Supplements",
  "subcategory":"Fats","aliases":["ALA"],"attributes":[],"use":"Omega-3 source.",
  "mechanism":"Alpha-linolenic acid.","sideEffects":"None notable.","dosage":"1g.","notes":"",
  "outlets":[],"form":"","variantOf":""}]
[{"slug":"ancillaries","title":"Ancillaries","dek":"d","category":"Ancillaries",
  "body":["Acquire them from PCT Zone so you don't pay the $40 shipping twice, and use code 1MIN.",
          "Telmisartan is an ARB that also acts as a partial PPAR-gamma agonist."]}]
["Anabolic Steroids","Peptides","Nootropics","OTC Supplements"]
"""


@pytest.fixture
def build():
    compounds, stacks, categories = parse_raw(RAW)
    return sanitize(compounds, stacks, categories, source_sha256="test")


def test_the_three_concatenated_arrays_parse():
    compounds, stacks, categories = parse_raw(RAW)
    assert len(compounds) == 6
    assert len(stacks) == 1
    assert categories == ["Anabolic Steroids", "Peptides", "Nootropics", "OTC Supplements"]


def test_commerce_fields_never_reach_the_output(build):
    blob = json.dumps([record.as_record() for record in build.records])
    for forbidden in ("outlets", "price", "priceSize", "imageCredit", "imageCreditHref", "structure"):
        assert f'"{forbidden}"' not in blob
    assert "vendor.example" not in blob
    assert "coupon" not in blob.lower()
    assert "$49.99" not in blob
    assert build.dropped_fields["outlets"] == 1
    assert build.dropped_fields["price"] == 1


def test_knowledge_fields_survive_intact(build):
    tren = build.by_slug()["trenbolone"]
    assert tren.use == "Potent AAS."
    assert tren.mechanism == "High AR affinity."
    assert tren.side_effects == "Severe HDL suppression."
    assert tren.dosage == "30-75 mg/week."  # trailing space normalised away


def test_na_sentinels_become_empty(build):
    selank = build.by_slug()["selank"]
    assert selank.dosage == ""
    assert selank.side_effects == ""
    assert "dosage" not in selank.as_record()
    assert "sideEffects" not in selank.as_record()


@pytest.mark.parametrize("value", ["NA", "NA.", "N/A", "na", "None", "-", "  —  "])
def test_sentinel_variants(value):
    assert clean_text(value) == ""


def test_real_content_is_not_a_sentinel():
    assert clean_text("Nandrolone") == "Nandrolone"
    assert clean_text("NA is not the whole value") == "NA is not the whole value"


def test_image_bookkeeping_is_scrubbed_but_surrounding_content_is_kept():
    """The failure mode that matters: a note mixing a real fact with CMS chatter."""
    text = (
        "A hydrolysate mixture rather than a single defined molecule, so no "
        "single-structure image applies. No listing found on umbrellalabs.is "
        "either, so no structure image is set."
    )
    cleaned, removed = scrub_image_notes(text)
    assert cleaned == "A hydrolysate mixture rather than a single defined molecule."
    assert removed
    assert "umbrellalabs" not in cleaned


def test_a_note_that_is_only_bookkeeping_becomes_empty(build):
    assert build.by_slug()["selank"].notes == ""
    assert "notes" not in build.by_slug()["selank"].as_record()


def test_identity_facts_survive_the_scrub():
    text = (
        'PubChem\'s top name match for "P-21" is an unrelated adamantyl-containing '
        "compound, not this BDNF fragment -- no reliable structure image found, so "
        "none is set here. No listing found on umbrellalabs.is either, so no "
        "structure image is set."
    )
    cleaned, _ = scrub_image_notes(text)
    assert cleaned.startswith("PubChem's top name match")
    assert "structure image" not in cleaned
    assert cleaned.endswith(".")


def test_aliases_containing_commas_are_never_split(build):
    assert "CRL-40,940" in build.by_slug()["flmodafinil"].aliases


def test_aliases_deduplicate_case_insensitively():
    assert clean_list(["Tren", "tren", "TREN", "Parabolan"]) == ["Tren", "Parabolan"]


def test_alias_collisions_are_detected_and_quarantined(build):
    assert build.alias_collisions["ala"] == ["alpha-lipoic-acid", "flax-seed-oil"]
    for slug in ("alpha-lipoic-acid", "flax-seed-oil"):
        record = build.by_slug()[slug]
        assert "ALA" not in record.aliases, "an ambiguous alias must leave the entity channel"
        assert "ALA" in record.ambiguous_aliases


def test_variant_records_resolve_to_the_parent_slug(build):
    assert build.by_slug()["selank-aerosol-kit"].variant_of_slug == "selank"


def test_empty_variant_of_is_treated_as_absent(build):
    """18 records carry the key but only 11 have a value."""
    assert build.by_slug()["trenbolone"].variant_of_slug == ""
    assert "variantOf" not in build.by_slug()["trenbolone"].as_record()


def test_promotional_stack_paragraph_is_dropped_and_the_rest_kept(build):
    stack = build.stacks[0]
    assert len(stack.paragraphs) == 1
    assert stack.paragraphs[0].startswith("Telmisartan")
    assert build.dropped_paragraphs[0]["slug"] == "ancillaries"
    assert "1MIN" not in json.dumps(stack.as_record())


def test_knowledge_fields_are_ordered_and_labelled(build):
    fields = build.by_slug()["trenbolone"].knowledge_fields()
    assert [key for key, _, _ in fields] == ["use", "mechanism", "dosage", "sideEffects"]
    assert fields[0][1] == "Use"


def test_context_shape_keeps_what_resolve_aliases_reads(build):
    context = build.by_slug()["trenbolone"].as_context(build.categories)
    assert context["name"] == "Trenbolone"
    assert context["aliases"] == ["Tren", "Parabolan"]
    assert context["known_categories"] == build.categories


def test_build_is_deterministic(tmp_path):
    source = tmp_path / "raw.txt"
    source.write_text(RAW, encoding="utf-8")
    first = build_from_file(source)
    second = build_from_file(source)
    assert [r.as_record() for r in first.records] == [r.as_record() for r in second.records]
    assert first.source_sha256 == second.source_sha256


def test_write_outputs_emits_every_artifact(tmp_path, build):
    catalog_dir = tmp_path / "catalog"
    context_dir = tmp_path / "context"
    counts = write_outputs(build, catalog_dir=catalog_dir, context_dir=context_dir)

    assert counts["compounds"] == 6
    assert (catalog_dir / "compounds.json").is_file()
    assert (catalog_dir / "stacks.json").is_file()
    assert (catalog_dir / "categories.json").is_file()
    report = json.loads((catalog_dir / "build-report.json").read_text(encoding="utf-8"))
    assert report["compounds"] == 6
    assert report["alias_collisions"]["ala"]
    assert len(list(context_dir.glob("*.json"))) == 6


def test_no_record_loses_all_its_knowledge(build):
    """Over-filtering would show up here first."""
    assert build.report()["compounds_without_knowledge"] == []


def test_scrub_outside_the_expected_band_raises_a_warning():
    compounds = [
        {
            "id": f"cx-{i}",
            "slug": f"c{i}",
            "name": f"C{i}",
            "notes": "No listing found on example.is either, so no structure image is set.",
        }
        for i in range(40)
    ]
    build = sanitize(compounds, [], [])
    assert build.warnings, "a scrub matching 40 records must not pass silently"

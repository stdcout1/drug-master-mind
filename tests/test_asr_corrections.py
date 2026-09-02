"""Known ASR misspellings, corrected before a source document is chunked."""

from __future__ import annotations

from dmm.ingestion.asr_corrections import correct_asr_errors, correct_document
from dmm.ingestion.source import CATALOG, TRANSCRIPT, SourceDocument, Unit, UnitGroup


def test_each_known_misspelling_is_corrected():
    cases = {
        "Trembolone is popular.": "Trenbolone is popular.",
        "ketoifen helps with tolerance": "ketotifen helps with tolerance",
        "fluoxymestralone overlaps with CPK": "fluoxymesterone overlaps with CPK",
        "clembutrol and climbutrol are the same thing": (
            "clenbuterol and clenbuterol are the same thing"
        ),
        "primabolin, or primobolin, whichever": "primobolan, or primobolan, whichever",
        "boldanone-deculinate is Equipoise": "boldenone undecylenate is Equipoise",
    }
    for text, expected in cases.items():
        assert correct_asr_errors(text) == expected


def test_correction_is_whole_word_only():
    """A misspelling glued inside a longer word must not fire.

    `trembolone` should not match inside some unrelated compound word that
    happens to contain it as a substring -- the same whole-token discipline
    `term_in` already holds elsewhere in this codebase.
    """
    text = "supertrembolonelike compound"
    assert correct_asr_errors(text) == text


def test_correction_preserves_sentence_initial_capitalisation():
    assert correct_asr_errors("Trembolone was discussed first.").startswith("Trenbolone")
    assert correct_asr_errors("then trembolone came up.").split()[1] == "trenbolone"


def test_correction_is_idempotent():
    """Running it twice must not double-correct or re-mangle already-correct text."""
    once = correct_asr_errors("Trembolone and ketoifen were both mentioned.")
    twice = correct_asr_errors(once)
    assert once == twice
    assert "Trenbolone and ketotifen were both mentioned." == once


def test_correct_document_only_touches_transcript_units():
    """Wiki and catalog prose is already clean; this list is a transcript fix."""
    wiki_doc = SourceDocument(
        source_id="w1",
        source_type="wiki",
        path=None,  # type: ignore[arg-type]
        sha256="x",
        groups=[UnitGroup(units=[Unit(id="u1", text="trembolone as written on the page")])],
    )
    corrected = correct_document(wiki_doc)
    assert corrected.groups[0].units[0].text == "trembolone as written on the page"

    catalog_doc = SourceDocument(
        source_id="c1",
        source_type=CATALOG,
        path=None,  # type: ignore[arg-type]
        sha256="x",
        groups=[UnitGroup(units=[Unit(id="u1", text="trembolone")])],
    )
    assert correct_document(catalog_doc).groups[0].units[0].text == "trembolone"


def test_correct_document_fixes_transcript_units():
    doc = SourceDocument(
        source_id="t1",
        source_type=TRANSCRIPT,
        path=None,  # type: ignore[arg-type]
        sha256="original-file-hash",
        groups=[UnitGroup(units=[Unit(id="u1", text="trembolone and ketoifen")])],
    )
    corrected = correct_document(doc)
    assert corrected.groups[0].units[0].text == "trenbolone and ketotifen"
    # The file hash is untouched: change detection stays keyed to the file,
    # not to this correction's output.
    assert corrected.sha256 == "original-file-hash"


def test_correct_document_preserves_unit_identity_and_meta():
    doc = SourceDocument(
        source_id="t1",
        source_type=TRANSCRIPT,
        path=None,  # type: ignore[arg-type]
        sha256="x",
        groups=[
            UnitGroup(
                units=[Unit(id="S000042", text="trembolone", meta={"start": 12.0, "end": 15.0})]
            )
        ],
    )
    unit = correct_document(doc).groups[0].units[0]
    assert unit.id == "S000042"
    assert unit.meta == {"start": 12.0, "end": 15.0}

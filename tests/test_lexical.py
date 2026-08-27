"""Lexical retrieval over medical terminology."""

from __future__ import annotations

from dmm.retrieval.bm25 import BM25Index
from dmm.retrieval.text import tokenize


def test_tokenizer_preserves_identifiers_and_their_variants():
    tokens = set(tokenize("IGF-1 rose while HDL-C fell"))
    assert "igf-1" in tokens
    assert "igf" in tokens
    assert "1" in tokens
    assert "igf1" in tokens, "a query written IGF1 must be able to match text written IGF-1"
    assert "hdl" in tokens


def test_tokenizer_bridges_the_other_direction():
    assert "igf" in tokenize("IGF1 levels")
    assert "1" in tokenize("IGF1 levels")


def test_digits_are_not_discarded():
    tokens = tokenize("17-alpha alkylated, T3 and T4")
    assert "17" in tokens
    assert "t3" in tokens
    assert "t4" in tokens


def test_exact_medical_term_is_retrievable():
    index = BM25Index.build(
        [
            ("a", "General discussion of training volume and recovery between sessions."),
            ("b", "The compound appears to raise IGF-1 in some users."),
            ("c", "Nutrition, sleep, and consistency matter more than anything else."),
        ]
    )
    hits = index.search("IGF-1", top_k=3)
    assert hits, "an exact medical term must return something"
    assert hits[0].doc_id == "b"


def test_query_spelling_variant_still_matches():
    index = BM25Index.build(
        [
            ("a", "Nothing relevant here about training."),
            ("b", "He mentioned IGF-1 briefly in passing."),
        ]
    )
    assert index.search("IGF1", top_k=2)[0].doc_id == "b"
    assert index.search("igf 1", top_k=2)[0].doc_id == "b"


def test_entity_channel_finds_documents_naming_the_compound():
    index = BM25Index.build(
        [
            ("a", "Metformin is a biguanide used for glucose control."),
            ("b", "Trenbolone is a nineteen-nor compound."),
            ("c", "Metformin and its gastrointestinal effects on an empty stomach."),
        ]
    )
    found = index.documents_containing(["metformin"], limit=5)
    assert set(found) == {"a", "c"}


def test_index_round_trips_through_disk(tmp_path):
    index = BM25Index.build([("a", "AMPK activation in skeletal muscle"), ("b", "unrelated")])
    path = tmp_path / "chunks.bm25"
    index.save(path)
    restored = BM25Index.load(path)
    assert restored is not None
    assert len(restored) == 2
    assert restored.search("AMPK", top_k=1)[0].doc_id == "a"


def test_repeated_query_terms_do_not_inflate_score():
    index = BM25Index.build([("a", "AMPK AMPK AMPK"), ("b", "AMPK and mitochondrial respiration")])
    once = index.search("AMPK", top_k=2)
    twice = index.search("AMPK AMPK", top_k=2)
    assert [hit.doc_id for hit in once] == [hit.doc_id for hit in twice]
    assert once[0].score == twice[0].score

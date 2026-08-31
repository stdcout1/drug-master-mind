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


def test_multi_word_names_require_every_word():
    """The defect this fixes: OR-ing tokens made "sleepy-time" match on "time"."""
    index = BM25Index.build(
        [
            ("a", "Training takes time and consistency above all else."),
            ("b", "Sleepy Time blend is dosed before bed for sleep onset."),
            ("c", "Borage oil is a source of gamma-linolenic acid."),
            ("d", "Fish oil at two grams daily is the usual recommendation."),
        ]
    )
    assert index.documents_containing(["Sleepy Time"], limit=5) == ["b"]
    assert index.documents_containing(["Borage Oil"], limit=5) == ["c"]


def test_a_term_whose_words_are_split_across_documents_does_not_match():
    index = BM25Index.build([("a", "sleepy"), ("b", "time")])
    assert index.documents_containing(["sleepy time"], limit=5) == []


def test_entity_matching_still_bridges_spelling_variants():
    index = BM25Index.build([("a", "He mentioned IGF-1 once."), ("b", "Nothing relevant.")])
    assert index.documents_containing(["IGF1"], limit=5) == ["a"]
    assert index.documents_containing(["IGF-1"], limit=5) == ["a"]


def test_documents_are_ranked_by_how_many_terms_matched():
    index = BM25Index.build(
        [
            ("a", "Trenbolone acetate and parabolan are both discussed here."),
            ("b", "Trenbolone alone appears in this passage."),
        ]
    )
    assert index.documents_containing(["trenbolone", "parabolan"], limit=5) == ["a", "b"]


def test_a_document_offered_twice_is_indexed_once():
    """Two sources can contain the same paragraph, and both halves must agree.

    A chunk ID is a content hash, so identical text in two transcripts is one ID
    and one vector-store point. A lexical index that kept both would report a
    corpus larger than the one being searched -- and worse, split the document's
    score across two positions while `contains` and the `allowed` filter saw
    only the later one. Six chunks of the real corpus are duplicated this way.
    """
    index = BM25Index.build(
        [
            ("shared", "metformin lowers fasting glucose"),
            ("shared", "metformin lowers fasting glucose"),
            ("other", "trenbolone does not aromatize"),
        ]
    )

    assert len(index) == 2
    assert index.document_ids == ["shared", "other"]
    assert index.contains("shared")

    hits = index.search("metformin glucose", top_k=5)
    assert [hit.doc_id for hit in hits] == ["shared"], "one document, one hit"
    assert index.search("metformin glucose", top_k=5, allowed={"shared"}), (
        "a filtered search must still find the document it was allowed"
    )

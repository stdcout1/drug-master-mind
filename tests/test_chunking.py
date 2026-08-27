"""Chunking: overlap, coverage, determinism, and provenance."""

from __future__ import annotations

from dmm.ingestion.chunker import (
    build_windows,
    chunk_document,
    chunk_identifier,
    chunk_transcript,
    embedding_text,
)
from dmm.ingestion.transcript_loader import Segment, load_transcript

from tests.conftest import write_transcript


def _segments(count: int, words: int = 12) -> list[Segment]:
    return [
        Segment(id=f"S{index:06d}", start=index * 30.0, end=(index + 1) * 30.0,
                text=" ".join(f"word{index}x{position}" for position in range(words)))
        for index in range(count)
    ]


def test_windows_cover_every_segment():
    segments = _segments(20)
    windows = build_windows(segments, chunk_size=300, chunk_overlap=100, min_chunk_chars=40)
    covered = set()
    for start, end in windows:
        covered.update(range(start, end))
    assert covered == set(range(len(segments))), "every segment must appear in at least one chunk"


def test_windows_overlap():
    segments = _segments(20)
    windows = build_windows(segments, chunk_size=300, chunk_overlap=100, min_chunk_chars=40)
    assert len(windows) > 1
    overlaps = [
        previous_end - next_start
        for (_, previous_end), (next_start, _) in zip(windows, windows[1:])
    ]
    assert all(value > 0 for value in overlaps), f"adjacent windows must share segments: {overlaps}"


def test_windows_always_advance_even_when_a_segment_exceeds_chunk_size():
    segments = _segments(6, words=200)
    windows = build_windows(segments, chunk_size=100, chunk_overlap=50, min_chunk_chars=10)
    starts = [start for start, _ in windows]
    assert starts == sorted(set(starts)), "windows must strictly advance"
    assert len(windows) == len(segments)


def test_chunk_ids_are_deterministic_and_content_addressed(workspace):
    path = write_transcript(
        workspace / "transcripts",
        "vid1",
        "Metformin and IGF-1",
        ["Metformin is a biguanide. " * 6, "It affects IGF-1 signalling. " * 6],
        drugs=["metformin"],
    )
    transcript = load_transcript(path)
    settings = dict(chunk_size=300, chunk_overlap=100, min_chunk_chars=40, context_chars=200)
    first = chunk_transcript(transcript, **settings)
    second = chunk_transcript(transcript, **settings)
    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]

    changed = chunk_identifier("vid1", first[0].unit_start_id, first[0].unit_end_id,
                               first[0].text + " extra")
    assert changed != first[0].chunk_id, "edited text must produce a different chunk id"


def test_chunk_payload_carries_full_provenance(workspace):
    path = write_transcript(
        workspace / "transcripts",
        "vid2",
        "Testosterone basics",
        ["Testosterone raises hematocrit. " * 5, "Estradiol matters too. " * 5, "Blood pressure. " * 5],
        drugs=["testosterone"],
        topics=["hematology"],
    )
    transcript = load_transcript(path)
    chunks = chunk_transcript(
        transcript, chunk_size=300, chunk_overlap=100, min_chunk_chars=40, context_chars=200
    )
    payload = chunks[0].payload()
    for key in (
        "chunk_id",
        "source_id",
        "text",
        "segment_start_id",
        "segment_end_id",
        "start_seconds",
        "end_seconds",
        "timestamp_start",
        "timestamp_end",
        "transcript_path",
        "transcript_sha256",
        "title",
        "url",
    ):
        assert key in payload, f"chunk payload lost {key}"
    assert payload["timestamp_start"] == "00:00:00"
    assert payload["source_id"] == "vid2"
    assert "testosterone" in payload["chunk_drugs"]
    assert len(chunks) > 1
    assert chunks[1].context_before, "later chunks must retain preceding context"


def test_chunk_text_is_verbatim_transcript_speech(workspace):
    spoken = "Trenbolone does not aromatize into estradiol."
    path = write_transcript(
        workspace / "transcripts", "vid3", "Tren", [spoken, "Another point entirely."]
    )
    transcript = load_transcript(path)
    chunks = chunk_transcript(
        transcript, chunk_size=4000, chunk_overlap=100, min_chunk_chars=10, context_chars=100
    )
    assert spoken in chunks[0].text, "chunking must not paraphrase or summarise the source"


def test_transcript_chunk_ids_survive_the_multi_source_refactor(workspace):
    """The frozen preimage.

    Transcript chunk IDs must keep hashing to the same value, because Qdrant
    point IDs derive from them. If this drifts, 12k existing points orphan under
    IDs no filter can reach and retrieval silently doubles up.
    """
    path = write_transcript(
        workspace / "transcripts",
        "vid9",
        "Golden",
        ["First segment of speech here.", "Second segment of speech here."],
    )
    transcript = load_transcript(path)
    chunks = chunk_document(
        transcript.as_document(),
        chunk_size=1400, chunk_overlap=400, min_chunk_chars=120, context_chars=500,
    )
    expected = chunk_identifier("vid9", "S000000", "S000001", chunks[0].text)
    assert chunks[0].chunk_id == expected
    assert chunks[0].source_id == "vid9"
    assert chunks[0].source_type == "transcript"


def test_transcript_embedding_text_is_byte_stable(workspace):
    """Guards 12,453 cached embeddings.

    Any change to how a transcript chunk's embedding text is composed invalidates
    every cache key and buys a full re-embed of the corpus.
    """
    path = write_transcript(workspace / "transcripts", "vid8", "A Title", ["Spoken words."])
    chunks = chunk_document(
        load_transcript(path).as_document(),
        chunk_size=1400, chunk_overlap=400, min_chunk_chars=10, context_chars=500,
    )
    assert embedding_text(chunks[0]) == "A Title\n\nSpoken words."


def test_a_chunk_never_spans_two_groups():
    from dmm.ingestion.source import SourceDocument, Unit, UnitGroup
    from pathlib import Path as _Path

    document = SourceDocument(
        source_id="doc1", source_type="wiki", path=_Path("x"), sha256="abc", title="Doc",
        groups=[
            UnitGroup(units=[Unit(id="a1", text="alpha one."), Unit(id="a2", text="alpha two.")],
                      label="Alpha"),
            UnitGroup(units=[Unit(id="b1", text="beta one.")], label="Beta"),
        ],
    )
    chunks = chunk_document(
        document, chunk_size=4000, chunk_overlap=100, min_chunk_chars=1, context_chars=0
    )
    assert len(chunks) == 2, "a group boundary must force a new chunk even with room to spare"
    assert "beta" not in chunks[0].text.lower()
    assert chunks[0].locator == "Doc > Alpha"
    assert chunks[1].locator == "Doc > Beta"
    assert "timestamp_start" not in chunks[0].payload(), "non-transcripts carry no timestamps"

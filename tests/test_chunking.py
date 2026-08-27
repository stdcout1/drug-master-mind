"""Chunking: overlap, coverage, determinism, and provenance."""

from __future__ import annotations

from dmm.ingestion.chunker import build_windows, chunk_transcript, chunk_identifier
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

    changed = chunk_identifier("vid1", first[0].segment_start_id, first[0].segment_end_id,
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
        "video_id",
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
    assert payload["video_id"] == "vid2"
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

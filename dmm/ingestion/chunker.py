"""Segment-aware overlapping chunking.

Chunks are built from whole transcript segments rather than by slicing raw
characters, so every chunk boundary is also a real speech boundary and its
timestamp range always resolves back to audio. Chunks overlap by a configurable
number of characters so a claim that straddles a boundary is retrievable from
both sides.

The goal is not to minimise chunk count. It is to make individual claims
findable while keeping enough surrounding speech that a retrieved passage is
interpretable on its own.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from dmm.ingestion.transcript_loader import Segment, Transcript

CHUNK_ID_VERSION = "c1"


def _timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def chunk_identifier(video_id: str, start_segment: str, end_segment: str, text: str) -> str:
    """Content-addressed, stable across runs.

    Because the text itself is hashed, an edited transcript yields new chunk IDs
    and the stale ones can be removed; an unchanged transcript yields byte-
    identical IDs and re-indexing is a no-op.
    """
    payload = f"{CHUNK_ID_VERSION}|{video_id}|{start_segment}|{end_segment}|{text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


@dataclass
class Chunk:
    chunk_id: str
    video_id: str
    chunk_index: int
    text: str
    segment_start_id: str
    segment_end_id: str
    start_seconds: float
    end_seconds: float
    context_before: str = ""
    context_after: str = ""
    source: dict[str, Any] = field(default_factory=dict)
    video_drugs: list[str] = field(default_factory=list)
    video_topics: list[str] = field(default_factory=list)
    chunk_drugs: list[str] = field(default_factory=list)

    def payload(self) -> dict[str, Any]:
        """Everything stored beside the vector.

        ``text`` is the original transcript wording, not a paraphrase.
        """
        return {
            "kind": "chunk",
            "chunk_id": self.chunk_id,
            "video_id": self.video_id,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "segment_start_id": self.segment_start_id,
            "segment_end_id": self.segment_end_id,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "timestamp_start": _timestamp(self.start_seconds),
            "timestamp_end": _timestamp(self.end_seconds),
            "context_before": self.context_before,
            "context_after": self.context_after,
            "video_drugs": self.video_drugs,
            "video_topics": self.video_topics,
            "chunk_drugs": self.chunk_drugs,
            **self.source,
        }


def _mentioned(text: str, names: list[str]) -> list[str]:
    lowered = text.lower()
    hits = []
    for name in names:
        needle = name.lower().strip()
        if needle and re.search(rf"(?<![a-z0-9]){re.escape(needle)}", lowered):
            hits.append(name)
    return hits


def _join(segments: list[Segment]) -> str:
    return " ".join(segment.text for segment in segments).strip()


def build_windows(
    segments: list[Segment], *, chunk_size: int, chunk_overlap: int, min_chunk_chars: int
) -> list[tuple[int, int]]:
    """Return ``(start, end_exclusive)`` segment index ranges.

    Overlap is expressed in characters and converted to whole trailing segments,
    and each window is guaranteed to advance by at least one segment so a single
    very long segment cannot stall the loop.
    """
    if not segments:
        return []
    lengths = [len(segment.text) + 1 for segment in segments]
    windows: list[tuple[int, int]] = []
    start = 0
    total = len(segments)

    while start < total:
        end = start
        size = 0
        while end < total and (size == 0 or size + lengths[end] <= chunk_size):
            size += lengths[end]
            end += 1
        windows.append((start, end))
        if end >= total:
            break

        back = 0
        cursor = end - 1
        while cursor > start and back + lengths[cursor] <= chunk_overlap:
            back += lengths[cursor]
            cursor -= 1
        if cursor == end - 1 and end - start > 1:
            # A single segment can be longer than the whole overlap budget —
            # transcript segments here run to ~30 seconds of speech. Taking the
            # budget literally would produce zero overlap and reintroduce the
            # boundary-loss problem overlap exists to prevent, so always carry
            # at least one segment forward.
            cursor -= 1
        start = max(start + 1, cursor + 1)

    # A short trailing window is folded into its predecessor rather than kept as
    # a fragment that would embed poorly and pollute lexical statistics.
    if len(windows) > 1:
        last_start, last_end = windows[-1]
        if len(_join(segments[last_start:last_end])) < min_chunk_chars:
            previous_start, _ = windows[-2]
            windows[-2] = (previous_start, last_end)
            windows.pop()
    return windows


def chunk_transcript(
    transcript: Transcript,
    *,
    chunk_size: int,
    chunk_overlap: int,
    min_chunk_chars: int,
    context_chars: int,
) -> list[Chunk]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunking.chunk_overlap must be smaller than chunking.chunk_size")

    segments = transcript.segments
    windows = build_windows(
        segments,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_chars=min_chunk_chars,
    )
    source = transcript.source_metadata()
    chunks: list[Chunk] = []

    for index, (start, end) in enumerate(windows):
        selected = segments[start:end]
        text = _join(selected)
        if not text:
            continue
        before = _join(segments[max(0, start - 3) : start])[-context_chars:] if context_chars else ""
        after = _join(segments[end : end + 3])[:context_chars] if context_chars else ""
        chunks.append(
            Chunk(
                chunk_id=chunk_identifier(
                    transcript.video_id, selected[0].id, selected[-1].id, text
                ),
                video_id=transcript.video_id,
                chunk_index=index,
                text=text,
                segment_start_id=selected[0].id,
                segment_end_id=selected[-1].id,
                start_seconds=selected[0].start,
                end_seconds=selected[-1].end,
                context_before=before,
                context_after=after,
                source=source,
                video_drugs=transcript.drugs_mentioned,
                video_topics=transcript.topics,
                chunk_drugs=_mentioned(text, transcript.drugs_mentioned),
            )
        )
    return chunks


def embedding_text(chunk: Chunk) -> str:
    """Text handed to the embedding model.

    The video title is prepended because transcript speech frequently uses
    pronouns for the compound under discussion ("it lowers your..."), which
    leaves the passage nearly unembeddable on its own.
    """
    header = chunk.source.get("title", "")
    return f"{header}\n\n{chunk.text}".strip() if header else chunk.text

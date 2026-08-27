"""Unit-aware overlapping chunking.

Chunks are built from whole source units rather than by slicing raw characters,
so every chunk boundary is also a real boundary in the source — a speech segment
for a transcript, a paragraph for a wiki page, a field for a catalog record.
Chunks overlap by a configurable number of characters so a claim that straddles
a boundary is retrievable from both sides.

A chunk never spans two :class:`UnitGroup` s. That is how section boundaries are
expressed without teaching the windower about them: a transcript is one group, a
wiki page is one group per heading section, a catalog record is one group.

The goal is not to minimise chunk count. It is to make individual claims
findable while keeping enough surrounding context that a retrieved passage is
interpretable on its own.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from dmm.ingestion.source import TRANSCRIPT, SourceDocument, Unit, UnitGroup

CHUNK_ID_VERSION = "c1"


def _timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def chunk_identifier(source_id: str, start_unit: str, end_unit: str, text: str) -> str:
    """Content-addressed, stable across runs.

    Because the text itself is hashed, an edited source yields new chunk IDs and
    the stale ones can be removed; an unchanged source yields byte-identical IDs
    and re-indexing is a no-op.

    The preimage is frozen. Transcript source IDs are video IDs and transcript
    unit IDs are segment IDs, so every chunk ID minted before the multi-source
    refactor still hashes to the same value — which is what lets the manifest
    version bump re-upsert the existing 12k points in place instead of orphaning
    them under IDs that no filter can reach.
    """
    payload = f"{CHUNK_ID_VERSION}|{source_id}|{start_unit}|{end_unit}|{text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


@dataclass
class Chunk:
    chunk_id: str
    source_id: str
    source_type: str
    chunk_index: int
    text: str
    unit_start_id: str
    unit_end_id: str
    locator: str = ""
    context_before: str = ""
    context_after: str = ""
    source: dict[str, Any] = field(default_factory=dict)
    group_metadata: dict[str, Any] = field(default_factory=dict)
    unit_metadata: dict[str, Any] = field(default_factory=dict)
    embed_header: str = ""
    source_drugs: list[str] = field(default_factory=list)
    source_topics: list[str] = field(default_factory=list)
    chunk_drugs: list[str] = field(default_factory=list)

    def payload(self) -> dict[str, Any]:
        """Everything stored beside the vector.

        ``text`` is the original source wording, not a paraphrase. Type-specific
        keys come from the group and unit metadata, so a catalog chunk carries no
        empty timestamp fields and a transcript chunk carries no empty heading
        fields.
        """
        return {
            "kind": "chunk",
            "chunk_id": self.chunk_id,
            "source_id": self.source_id,
            "source_type": self.source_type,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "locator": self.locator,
            "unit_start_id": self.unit_start_id,
            "unit_end_id": self.unit_end_id,
            "context_before": self.context_before,
            "context_after": self.context_after,
            "source_drugs": self.source_drugs,
            "source_topics": self.source_topics,
            "chunk_drugs": self.chunk_drugs,
            **self.source,
            **self.group_metadata,
            **self.unit_metadata,
        }


def _mentioned(text: str, names: Sequence[str]) -> list[str]:
    lowered = text.lower()
    hits = []
    for name in names:
        needle = name.lower().strip()
        if needle and re.search(rf"(?<![a-z0-9]){re.escape(needle)}", lowered):
            hits.append(name)
    return hits


def _join(units: Sequence[Unit]) -> str:
    return " ".join(unit.text for unit in units).strip()


def build_windows(
    units: Sequence[Any], *, chunk_size: int, chunk_overlap: int, min_chunk_chars: int
) -> list[tuple[int, int]]:
    """Return ``(start, end_exclusive)`` index ranges over ``units``.

    Works on anything with a ``.text`` attribute. Overlap is expressed in
    characters and converted to whole trailing units, and each window is
    guaranteed to advance by at least one unit so a single very long unit cannot
    stall the loop.
    """
    if not units:
        return []
    lengths = [len(unit.text) + 1 for unit in units]
    windows: list[tuple[int, int]] = []
    start = 0
    total = len(units)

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
            # A single unit can be longer than the whole overlap budget —
            # transcript segments here run to ~30 seconds of speech. Taking the
            # budget literally would produce zero overlap and reintroduce the
            # boundary-loss problem overlap exists to prevent, so always carry
            # at least one unit forward.
            cursor -= 1
        start = max(start + 1, cursor + 1)

    # A short trailing window is folded into its predecessor rather than kept as
    # a fragment that would embed poorly and pollute lexical statistics.
    if len(windows) > 1:
        last_start, last_end = windows[-1]
        if len(_join(units[last_start:last_end])) < min_chunk_chars:
            previous_start, _ = windows[-2]
            windows[-2] = (previous_start, last_end)
            windows.pop()
    return windows


def _unit_payload(document: SourceDocument, selected: Sequence[Unit]) -> dict[str, Any]:
    """Per-chunk positional metadata, which only some source types have."""
    if document.source_type != TRANSCRIPT:
        return {}
    start = float(selected[0].meta.get("start", 0.0))
    end = float(selected[-1].meta.get("end", 0.0))
    return {
        "segment_start_id": selected[0].id,
        "segment_end_id": selected[-1].id,
        "start_seconds": start,
        "end_seconds": end,
        "timestamp_start": _timestamp(start),
        "timestamp_end": _timestamp(end),
    }


def _locator(document: SourceDocument, group: UnitGroup, unit_payload: dict[str, Any]) -> str:
    """One human-readable string per chunk, so no consumer branches on type."""
    title = document.title or document.source_id
    if document.source_type == TRANSCRIPT:
        span = f"{unit_payload.get('timestamp_start', '')}-{unit_payload.get('timestamp_end', '')}"
        return f"{title} @ {span}".strip()
    if group.label:
        return f"{title} > {group.label}"
    return title


def chunk_document(
    document: SourceDocument,
    *,
    chunk_size: int,
    chunk_overlap: int,
    min_chunk_chars: int,
    context_chars: int,
) -> list[Chunk]:
    """Window every group independently; a chunk never spans two groups."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunking.chunk_overlap must be smaller than chunking.chunk_size")

    provenance = document.provenance()
    chunks: list[Chunk] = []
    index = 0

    for group in document.groups:
        units = group.units
        windows = build_windows(
            units,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            min_chunk_chars=min_chunk_chars,
        )
        for start, end in windows:
            selected = units[start:end]
            text = _join(selected)
            if not text:
                continue
            before = _join(units[max(0, start - 3) : start])[-context_chars:] if context_chars else ""
            after = _join(units[end : end + 3])[:context_chars] if context_chars else ""
            unit_payload = _unit_payload(document, selected)
            chunks.append(
                Chunk(
                    chunk_id=chunk_identifier(
                        document.source_id, selected[0].id, selected[-1].id, text
                    ),
                    source_id=document.source_id,
                    source_type=document.source_type,
                    chunk_index=index,
                    text=text,
                    unit_start_id=selected[0].id,
                    unit_end_id=selected[-1].id,
                    locator=_locator(document, group, unit_payload),
                    context_before=before,
                    context_after=after,
                    source=provenance,
                    group_metadata=group.metadata,
                    unit_metadata=unit_payload,
                    embed_header=group.embed_header,
                    source_drugs=document.drugs,
                    source_topics=document.topics,
                    chunk_drugs=_mentioned(text, document.drugs),
                )
            )
            index += 1
    return chunks


def embedding_text(chunk: Chunk) -> str:
    """Text handed to the embedding model.

    A header is prepended because source text frequently fails to name its own
    subject — transcript speech uses pronouns ("it lowers your..."), and a
    catalog ``mechanism`` sentence often never repeats the compound name. Without
    it those passages are nearly unembeddable.

    Transcripts deliberately leave ``embed_header`` empty and fall through to the
    title, so their embedding text — and therefore all 12k cached embedding keys
    — is byte-identical to what it was before groups existed.
    """
    header = chunk.embed_header or chunk.source.get("title", "")
    return f"{header}\n\n{chunk.text}".strip() if header else chunk.text


def chunk_transcript(transcript, **kwargs) -> list[Chunk]:
    """Compatibility wrapper over :func:`chunk_document`."""
    return chunk_document(transcript.as_document(), **kwargs)

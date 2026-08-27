"""The source abstraction shared by every corpus input.

The pipeline began with one input shape — a timestamped video transcript — and
the vocabulary leaked everywhere: ``video_id`` on chunks and facts, a ``videos``
manifest, ``delete_by_video``. Adding wiki pages and catalog records means that
vocabulary has to generalise without the payload filling up with fields that are
null for two source types out of three.

The model is deliberately thin:

* a :class:`Unit` is the smallest indivisible piece of text — one transcript
  segment, one wiki paragraph, one catalog field;
* a :class:`UnitGroup` is a run of units a chunk may never span — one transcript,
  one wiki section, one catalog record;
* a :class:`SourceDocument` is one file's worth of groups plus its provenance.

Grouping is what keeps ``build_windows`` unchanged. Rather than teaching the
windower about section boundaries, boundaries are expressed by putting units in
different groups and windowing each group independently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Protocol, runtime_checkable

TRANSCRIPT = "transcript"
WIKI = "wiki"
CATALOG = "catalog"
CATALOG_STACK = "catalog_stack"


@dataclass(frozen=True)
class Unit:
    """One indivisible piece of source text.

    Structurally compatible with ``transcript_loader.Segment``, which is why
    ``build_windows`` works on both without modification.
    """

    id: str
    text: str
    # Type-specific positional data: seconds for a transcript segment, the field
    # name for a catalog record, the paragraph index for a wiki page.
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class UnitGroup:
    """A run of units that a single chunk may not span."""

    units: list[Unit] = field(default_factory=list)
    # Merged into the payload of every chunk built from this group.
    metadata: dict[str, Any] = field(default_factory=dict)
    # Prepended to the text handed to the embedding model. Left empty for
    # transcripts so their embedding-cache keys never change.
    embed_header: str = ""
    # Human-readable locator prefix, e.g. a wiki heading path.
    label: str = ""


@dataclass
class SourceDocument:
    """One indexable file, whatever kind of source it came from."""

    source_id: str
    source_type: str
    path: Path
    sha256: str
    title: str = ""
    url: str = ""
    groups: list[UnitGroup] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    drugs: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)

    def provenance(self) -> dict[str, Any]:
        """Fields carried onto every chunk and fact derived from this document."""
        record = {
            "source_id": self.source_id,
            "source_type": self.source_type,
            "title": self.title,
            "url": self.url,
            "source_path": str(self.path).replace("\\", "/"),
            "source_sha256": self.sha256,
        }
        if self.source_type == TRANSCRIPT:
            # Retained under their original names so debug artifacts and
            # dossiers written before the multi-source refactor stay readable.
            record["video_id"] = self.source_id
            record["transcript_path"] = record["source_path"]
            record["transcript_sha256"] = self.sha256
        return {**record, **self.metadata}

    @property
    def unit_count(self) -> int:
        return sum(len(group.units) for group in self.groups)


@runtime_checkable
class SourceLoader(Protocol):
    """Mirrors ``iter_transcripts``: yields ``(path, document, error)``.

    Reporting a bad file rather than raising is what stops one malformed record
    from ending a 300-file ingestion run.
    """

    source_type: str

    def iter_documents(self) -> Iterator[tuple[Path, SourceDocument | None, str | None]]:
        ...

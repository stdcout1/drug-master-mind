"""Read finalized transcripts produced by ``pipeline.py``.

The loader is read-only. It never rewrites, summarizes, or replaces a source
transcript: the original text stays the corpus of record and everything
downstream carries identifiers that resolve back to it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class Segment:
    id: str
    start: float
    end: float
    text: str


@dataclass
class Transcript:
    video_id: str
    path: Path
    sha256: str
    title: str = ""
    url: str = ""
    channel: str = ""
    upload_date: str = ""
    duration: int = 0
    segments: list[Segment] = field(default_factory=list)
    executive_summary: str = ""
    topics: list[str] = field(default_factory=list)
    drugs_mentioned: list[str] = field(default_factory=list)
    key_points: list[dict[str, Any]] = field(default_factory=list)
    topic_spans: list[dict[str, Any]] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return " ".join(segment.text for segment in self.segments)

    def source_metadata(self) -> dict[str, Any]:
        """Provenance carried onto every chunk and fact derived from this file."""
        return {
            "video_id": self.video_id,
            "title": self.title,
            "url": self.url,
            "channel": self.channel,
            "upload_date": self.upload_date,
            "transcript_path": str(self.path).replace("\\", "/"),
            "transcript_sha256": self.sha256,
        }


def _as_float(value: Any, fallback: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _as_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [" ".join(str(item).split()) for item in value if isinstance(item, str) and item.strip()]


def load_transcript(path: Path) -> Transcript:
    raw = path.read_bytes()
    record = json.loads(raw.decode("utf-8"))
    if not isinstance(record, dict):
        raise ValueError(f"{path}: top-level JSON value must be an object")

    segments_raw = record.get("segments")
    if not isinstance(segments_raw, list) or not segments_raw:
        raise ValueError(f"{path}: missing or empty 'segments'")

    segments: list[Segment] = []
    for index, item in enumerate(segments_raw):
        if not isinstance(item, dict):
            continue
        text = " ".join(str(item.get("text", "")).split())
        if not text:
            continue
        segments.append(
            Segment(
                id=str(item.get("id") or f"S{index:06d}"),
                start=_as_float(item.get("start")),
                end=_as_float(item.get("end")),
                text=text,
            )
        )
    if not segments:
        raise ValueError(f"{path}: no segments carried usable text")

    summary = record.get("summary") if isinstance(record.get("summary"), dict) else {}
    try:
        duration = int(record.get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0

    return Transcript(
        video_id=str(record.get("id") or path.stem),
        path=path,
        sha256=hashlib.sha256(raw).hexdigest(),
        title=str(record.get("title") or ""),
        url=str(record.get("webpage_url") or ""),
        channel=str(record.get("channel") or record.get("uploader") or ""),
        upload_date=str(record.get("upload_date") or ""),
        duration=duration,
        segments=segments,
        executive_summary=str(summary.get("executive_summary") or ""),
        topics=_as_str_list(summary.get("topics")),
        drugs_mentioned=_as_str_list(summary.get("drugs_mentioned")),
        key_points=[item for item in summary.get("key_points", []) if isinstance(item, dict)],
        topic_spans=[item for item in summary.get("topic_spans", []) if isinstance(item, dict)],
    )


def iter_transcripts(directory: Path) -> Iterator[tuple[Path, Transcript | None, str | None]]:
    """Yield ``(path, transcript, error)`` for every transcript JSON file.

    A malformed file is reported rather than raised so one bad record cannot
    stop a 300-file ingestion run.
    """
    for path in sorted(directory.glob("*.json")):
        try:
            yield path, load_transcript(path), None
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            yield path, None, str(exc)


def transcript_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

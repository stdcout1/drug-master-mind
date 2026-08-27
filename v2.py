#!/usr/bin/env python3
"""Build a source-local transcript retrieval corpus from finalized transcripts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 2


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("top-level JSON value must be an object")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build transcript retrieval artifacts.")
    parser.add_argument("--transcripts-dir", type=Path, default=Path("transcripts"))
    parser.add_argument("--output-dir", type=Path, default=Path("knowledge-index"))
    return parser.parse_args()


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def segment_range(segments: list[dict[str, Any]], start_id: str | None, end_id: str | None) -> list[dict[str, Any]]:
    positions = {item.get("id"): index for index, item in enumerate(segments)}
    if start_id not in positions or end_id not in positions:
        return []
    start, end = positions[start_id], positions[end_id]
    if start > end:
        start, end = end, start
    return segments[start : end + 1]


def build(transcripts_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    entities: dict[str, dict[str, Any]] = {}
    topics: dict[str, dict[str, Any]] = {}
    passages: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    hashes: list[str] = []

    for path in sorted(transcripts_dir.glob("*.json")):
        try:
            raw = path.read_bytes()
            record = json.loads(raw)
            summary = record["summary"]
            segments = record["segments"]
            if not isinstance(summary, dict) or not isinstance(segments, list):
                raise ValueError("missing summary or segments")
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            errors.append({"path": str(path), "error": str(exc)})
            continue

        video_id = str(record.get("id") or path.stem)
        hashes.append(hashlib.sha256(raw).hexdigest())
        source = {"video_id": video_id, "title": record.get("title"), "url": record.get("webpage_url")}
        video_entities: list[dict[str, Any]] = []
        for mention in summary.get("drugs_mentioned", []):
            if not isinstance(mention, str) or not mention.strip():
                continue
            name = " ".join(mention.split())
            entity_id = f"drug:{slug(name)}"
            entity = entities.setdefault(entity_id, {"entity_id": entity_id, "canonical_name": name, "entity_type": "drug-or-agent", "aliases": [name], "normalization_status": "unreviewed", "source_mention_count": 0, "passage_ids": [], "topic_ids": []})
            entity["source_mention_count"] += 1
            video_entities.append(entity)

        def add_passage(kind: str, annotation: dict[str, Any], topic_label: str | None = None) -> None:
            selected = segment_range(segments, annotation.get("start_segment_id"), annotation.get("end_segment_id"))
            if not selected:
                return
            text = " ".join(str(item.get("text", "")).strip() for item in selected).strip()
            if not text:
                return
            passage_id = f"passage:{video_id}:{len(passages):04d}"
            text_lower = text.lower()
            entity_ids = [item["entity_id"] for item in video_entities if item["canonical_name"].lower() in text_lower]
            topic_ids: list[str] = []
            if topic_label:
                topic_id = f"topic:{slug(topic_label)}"
                topic = topics.setdefault(topic_id, {"topic_id": topic_id, "label": topic_label, "aliases": [topic_label], "passage_ids": [], "entity_ids": []})
                topic_ids.append(topic_id)
                topic["passage_ids"].append(passage_id)
                for entity_id in entity_ids:
                    if entity_id not in topic["entity_ids"]:
                        topic["entity_ids"].append(entity_id)
            passage = {"passage_id": passage_id, "video_id": video_id, "transcript_path": str(path), "transcript_sha256": hashes[-1], "segment_start_id": selected[0].get("id"), "segment_end_id": selected[-1].get("id"), "start_seconds": selected[0].get("start"), "end_seconds": selected[-1].get("end"), "text": text, "entity_ids": entity_ids, "topic_ids": topic_ids, "annotation_source": "summary", "claim_mode": kind, "summary_text": annotation.get("point") or annotation.get("note"), "source_ref": source}
            passages.append(passage)
            for entity_id in entity_ids:
                entities[entity_id]["passage_ids"].append(passage_id)
                for topic_id in topic_ids:
                    if topic_id not in entities[entity_id]["topic_ids"]:
                        entities[entity_id]["topic_ids"].append(topic_id)

        for point in summary.get("key_points", []):
            if isinstance(point, dict):
                add_passage("speaker-report", point)
        for span in summary.get("topic_spans", []):
            if isinstance(span, dict) and isinstance(span.get("topic"), str):
                add_passage("topic-summary", span, span["topic"])

    corpus_hash = hashlib.sha256("".join(sorted(hashes)).encode()).hexdigest()
    catalog = {"schema_version": SCHEMA_VERSION, "build_id": corpus_hash[:16], "generated_at": datetime.now(UTC).isoformat(), "transcript_corpus_sha256": corpus_hash, "entities": list(entities.values()), "topics": list(topics.values()), "errors": errors}
    return catalog, passages


def main() -> int:
    args = parse_args()
    if not args.transcripts_dir.is_dir():
        raise SystemExit(f"Transcript directory not found: {args.transcripts_dir}")
    catalog, passages = build(args.transcripts_dir)
    write_text(args.output_dir / "catalog.v2.json", json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
    write_text(args.output_dir / "passages.v2.jsonl", "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in passages))
    print(f"[done] {len(catalog['entities'])} entities, {len(catalog['topics'])} topics, {len(passages)} passages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

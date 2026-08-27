"""Per-section debug artifacts.

When a finished report omits something it should have contained, these files
answer *which stage lost it*: the planner never searched for it, retrieval never
found it, the coverage pass never noticed, the organizer discarded it, or the
writer left it out. Without them that question is unanswerable at a scale of
hundreds of reports.

Writing is off by default in production via ``debug.save_intermediate_results``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "unnamed"


class DebugWriter:
    def __init__(self, root: Path, *, enabled: bool) -> None:
        self.root = root
        self.enabled = enabled
        self.written: list[str] = []

    def section_dir(self, drug: str, section_id: str) -> Path:
        return self.root / slugify(drug) / slugify(section_id)

    def write_json(self, drug: str, section_id: str, name: str, payload: Any) -> Path | None:
        if not self.enabled:
            return None
        directory = self.section_dir(drug, section_id)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{name}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self.written.append(str(path))
        return path

    def write_text(self, drug: str, section_id: str, name: str, text: str) -> Path | None:
        if not self.enabled:
            return None
        directory = self.section_dir(drug, section_id)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / name
        path.write_text(text, encoding="utf-8")
        self.written.append(str(path))
        return path

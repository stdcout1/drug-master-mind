"""Index the r/steroids wiki dump as a corpus source.

The dump is Reddit's wikipage API format, one JSON file per page. It is the
richest non-transcript material available: ~50 compound monographs carrying
molecular weights, half-lives, anabolic/androgenic ratios, and real journal
bibliographies, plus harm-reduction and bloodwork references.

Four things about this source are not obvious and each breaks a naive parser:

* **Reddit markdown allows `#Heading` with no space.** A CommonMark heading
  regex matches 27 of 110 pages; the relaxed one matches 102. Get this wrong and
  four fifths of the corpus parses as one undifferentiated blob.
* **Almost every page uses CRLF.** With ``re.M``, ``$`` matches before ``\\n``,
  so every value captured from a ``**Key:** value`` line would carry a trailing
  carriage return. Normalised at load, before anything else touches the text.
* **The wiki carries commerce too**, which is easy to miss when only the catalog
  looks like a CMS export. ``bloodwork/list`` says *Use discount code "WIKI" for
  15% off* and ``sides/hypertrophic_cariomyopathy`` carries a personal affiliate
  code. Those are scrubbed at line level rather than by dropping the pages,
  which are otherwise substantial references.
* **A page can carry no heading at all.** Eight do, three of which are real
  content, so a heading-required splitter would silently drop them.

Which pages are indexed is an editorial decision and lives in
``config/wiki_sources.yaml``, not here.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator

import yaml

from dmm.ingestion.source import WIKI, SourceDocument, Unit, UnitGroup

# Reddit's dialect: `#Heading` with no space is valid and overwhelmingly common.
HEADING = re.compile(r"^(#{1,6})\s*(\S.*?)\s*$")
TABLE_ROW = re.compile(r"^\s*\|?(.+\|.+?)\|?\s*$")
TABLE_DIVIDER = re.compile(r"^[\s|:-]+$")
LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+\S")

# A metadata key must look like a label, not a sentence. Without the shape
# constraint the same regex captures a 400-character dosing sentence as a "key".
METADATA_LINE = re.compile(r"^\*\*(?P<key>[^*]{1,48}?):?\*\*:?\s*(?P<value>.*)$")
METADATA_MAX_WORDS = 6

REFERENCES_HEADING = re.compile(r"^(?:references|sources|further reading|citations)\b", re.I)

# Reddit-internal markup that means nothing outside the forum.
REDDIT_USER = re.compile(r"/?u/[A-Za-z0-9_-]+")
REDDIT_SUB = re.compile(r"/?r/[A-Za-z0-9_]+")
WIKI_LINK = re.compile(r"\[([^\]]+)\]\(/r/[^)]+\)")
MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\((?:https?://|/)[^)]*\)")

# Promotional lines. Line-scoped, because the pages carrying them are otherwise
# substantial references that should not be dropped wholesale.
COMMERCE_LINE = re.compile(
    r"discount code|coupon code|use my coupon|%\s*off\b|use code\b|\bpromo code\b",
    re.IGNORECASE,
)

# Whisper-style transcription damage does not apply here, but the dump itself has
# mojibake from Greek letters and degree signs lost in an encoding round-trip.
MOJIBAKE = re.compile(r"�+|\?{2,}")


@dataclass
class WikiPolicy:
    root: Path
    subreddit: str = "steroids"
    default_include: bool = True
    strict: bool = True
    excludes: list[dict[str, str]] = field(default_factory=list)
    metadata_pages: set[str] = field(default_factory=set)
    synonyms: dict[str, str] = field(default_factory=dict)
    table_mode: str = "rows"

    @classmethod
    def load(cls, path: Path, *, root_override: Path | None = None) -> "WikiPolicy":
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        synonyms: dict[str, str] = {}
        for canonical, variants in (raw.get("metadata_synonyms") or {}).items():
            for variant in variants:
                synonyms[str(variant).strip().lower()] = str(canonical)
        return cls(
            root=root_override or Path(raw.get("root", "reddit_wiki_dump/r/steroids/wiki")),
            subreddit=str(raw.get("subreddit", "steroids")),
            default_include=str(raw.get("default", "include")).lower() == "include",
            strict=bool(raw.get("strict", True)),
            excludes=[
                {"path": str(item.get("path", "")), "reason": str(item.get("reason", ""))}
                for item in (raw.get("exclude") or [])
                if item.get("path")
            ],
            metadata_pages={str(item) for item in (raw.get("metadata_block") or [])},
            synonyms=synonyms,
            table_mode=str((raw.get("tables") or {}).get("default", "rows")),
        )

    def decide(self, page: str) -> tuple[bool, str, str]:
        """Return ``(include, rule, reason)`` for one wiki-relative page path."""
        for rule in self.excludes:
            if fnmatch.fnmatchcase(page, rule["path"]) or page == rule["path"]:
                return False, rule["path"], rule["reason"]
        return self.default_include, "default", ""

    def unmatched(self, pages: set[str]) -> list[str]:
        """Exclusion rules matching nothing on disk — a typo or dump drift."""
        return [
            rule["path"]
            for rule in self.excludes
            if not any(fnmatch.fnmatchcase(page, rule["path"]) or page == rule["path"] for page in pages)
        ]


def normalize(text: str) -> str:
    """Line endings first, then reddit markup, then encoding damage."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = WIKI_LINK.sub(r"\1", text)
    text = MARKDOWN_LINK.sub(r"\1", text)
    text = REDDIT_USER.sub("a contributor", text)
    text = REDDIT_SUB.sub("the forum", text)
    text = MOJIBAKE.sub("", text)
    return text


def scrub_commerce(text: str) -> tuple[str, list[str]]:
    kept, removed = [], []
    for line in text.split("\n"):
        (removed if COMMERCE_LINE.search(line) else kept).append(line)
    return "\n".join(kept), [line.strip()[:200] for line in removed if line.strip()]


def split_references(text: str) -> tuple[str, list[str]]:
    """Detach a trailing bibliography.

    Inline `(1,2)` markers are absent from all but two pages, so a claim cannot
    be mapped to a specific reference. The list is kept at page level instead of
    being chunked as if it were prose.
    """
    lines = text.split("\n")
    for index, line in enumerate(lines):
        match = HEADING.match(line)
        if match and REFERENCES_HEADING.match(match.group(2)):
            body = "\n".join(lines[:index])
            refs = [item.strip() for item in lines[index + 1 :] if item.strip()]
            return body, refs
    return text, []


def extract_metadata(preamble: str, synonyms: dict[str, str]) -> dict[str, str]:
    """Parse the `**Key:** value` block that opens most compound monographs."""
    found: dict[str, str] = {}
    for line in preamble.split("\n"):
        match = METADATA_LINE.match(line.strip())
        if not match:
            continue
        key = match.group("key").strip()
        value = match.group("value").strip()
        if not value or len(key.split()) > METADATA_MAX_WORDS or key[-1:] in ".?!":
            continue
        found[synonyms.get(key.lower(), key.lower().replace(" ", "_"))] = value
    return found


def _table_units(rows: list[str], start: int, mode: str) -> list[Unit]:
    """One unit per data row, header prepended, so each row is retrievable alone."""
    cells = [[cell.strip() for cell in TABLE_ROW.match(row).group(1).split("|")] for row in rows]
    if mode == "drop" or len(cells) < 2:
        return []
    if mode == "block":
        return [Unit(id=f"t{start:03d}", text="\n".join(rows), meta={"kind": "table"})]
    header = cells[0]
    units: list[Unit] = []
    for offset, row in enumerate(cells[1:]):
        if TABLE_DIVIDER.match(" ".join(row)):
            continue
        pairs = [
            f"{header[index] if index < len(header) else 'value'}: {value}"
            for index, value in enumerate(row)
            if value
        ]
        if pairs:
            units.append(
                Unit(id=f"t{start + offset:03d}", text=" | ".join(pairs), meta={"kind": "table_row"})
            )
    return units


def _block_units(body: str, mode: str) -> list[Unit]:
    """Paragraphs, list blocks, and tables — each kept atomic."""
    units: list[Unit] = []
    buffer: list[str] = []
    table: list[str] = []

    def flush_text() -> None:
        text = " ".join(" ".join(buffer).split()).strip()
        buffer.clear()
        if len(text) > 2:
            units.append(Unit(id=f"p{len(units):03d}", text=text, meta={"kind": "prose"}))

    def flush_table() -> None:
        if table:
            units.extend(_table_units(table, len(units), mode))
            table.clear()

    for line in body.split("\n"):
        stripped = line.strip()
        is_table = "|" in stripped and TABLE_ROW.match(stripped) and not stripped.startswith("**")
        if is_table:
            flush_text()
            table.append(stripped)
            continue
        flush_table()
        if not stripped:
            flush_text()
        elif LIST_ITEM.match(line) and buffer and not LIST_ITEM.match(buffer[-1]):
            flush_text()
            buffer.append(stripped)
        else:
            buffer.append(stripped)
    flush_text()
    flush_table()
    return units


def parse_page(
    page: str, content: str, policy: WikiPolicy
) -> tuple[list[UnitGroup], dict[str, Any], list[str], list[str]]:
    """Return ``(groups, metadata, references, removed_commerce)``."""
    text = normalize(content)
    text, removed = scrub_commerce(text)
    text, references = split_references(text)

    lines = text.split("\n")
    sections: list[tuple[list[str], list[str]]] = []
    heading_stack: list[str] = []
    current: list[str] = []
    current_path: list[str] = []

    for line in lines:
        match = HEADING.match(line)
        if match:
            if current:
                sections.append((list(current_path), current))
                current = []
            level = len(match.group(1))
            heading_stack = heading_stack[: level - 1]
            heading_stack.append(match.group(2))
            current_path = list(heading_stack)
        else:
            current.append(line)
    if current:
        sections.append((list(current_path), current))

    metadata: dict[str, Any] = {}
    if page in policy.metadata_pages and sections:
        metadata = extract_metadata("\n".join(sections[0][1]), policy.synonyms)

    groups: list[UnitGroup] = []
    for path, body_lines in sections:
        units = _block_units("\n".join(body_lines), policy.table_mode)
        if not units:
            continue
        label = " > ".join(path) if path else "overview"
        groups.append(
            UnitGroup(
                units=units,
                metadata={"heading": path[-1] if path else "", "heading_path": path},
                embed_header=label,
                label=label,
            )
        )
    return groups, metadata, references, removed


class WikiLoader:
    """Adapts the r/steroids wiki dump to the shared loader protocol."""

    source_type = WIKI

    def __init__(self, policy: WikiPolicy, *, report_path: Path | None = None) -> None:
        self.policy = policy
        self.report_path = report_path
        self.decisions: list[dict[str, Any]] = []

    def _pages(self) -> dict[str, Path]:
        root = self.policy.root
        if not root.is_dir():
            return {}
        return {
            str(path.relative_to(root)).replace("\\", "/")[:-5]: path
            for path in sorted(root.rglob("*.json"))
        }

    def iter_documents(self) -> Iterator[tuple[Path, SourceDocument | None, str | None]]:
        pages = self._pages()
        if not pages:
            return

        missing = self.policy.unmatched(set(pages))
        if missing and self.policy.strict:
            raise ValueError(
                "wiki policy rules match no page on disk: "
                + ", ".join(sorted(missing))
                + " (set strict: false in config/wiki_sources.yaml to allow)"
            )

        for page, path in pages.items():
            include, rule, reason = self.policy.decide(page)
            if not include:
                self.decisions.append(
                    {"path": page, "disposition": "exclude", "rule": rule, "reason": reason}
                )
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                content = str((payload.get("data") or {}).get("content_md") or "")
            except (OSError, json.JSONDecodeError, AttributeError) as exc:
                yield path, None, str(exc)
                continue
            if not content.strip():
                self.decisions.append(
                    {"path": page, "disposition": "exclude", "rule": "empty", "reason": "no content_md"}
                )
                continue

            data = payload.get("data") or {}
            groups, metadata, references, removed = parse_page(page, content, self.policy)
            if not groups:
                self.decisions.append(
                    {"path": page, "disposition": "exclude", "rule": "empty", "reason": "no usable units"}
                )
                continue

            revision = data.get("revision_date")
            title = page.rsplit("/", 1)[-1].replace("_", " ").title()
            document = SourceDocument(
                source_id=f"wiki:{self.policy.subreddit}/{page}",
                source_type=WIKI,
                path=path,
                sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
                title=title,
                url=f"https://www.reddit.com/r/{self.policy.subreddit}/wiki/{page}",
                groups=groups,
                metadata={
                    "wiki_path": page,
                    "subreddit": self.policy.subreddit,
                    "revision_date": (
                        datetime.fromtimestamp(revision, UTC).date().isoformat()
                        if isinstance(revision, (int, float))
                        else ""
                    ),
                    "revision_id": str(data.get("revision_id") or ""),
                    "page_references": references,
                    "page_metadata": metadata,
                },
                topics=list(metadata.keys()),
            )
            self.decisions.append(
                {
                    "path": page,
                    "disposition": "include",
                    "rule": rule or "default",
                    "reason": reason,
                    "sections": len(groups),
                    "units": document.unit_count,
                    "references": len(references),
                    "metadata_fields": len(metadata),
                    "commerce_lines_removed": len(removed),
                }
            )
            yield path, document, None

        self.write_report()

    def write_report(self) -> None:
        """One row per file seen, including the kept ones, so the policy is auditable."""
        if self.report_path is None:
            return
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text(
            json.dumps(
                {
                    "generated_at": datetime.now(UTC).isoformat(),
                    "root": str(self.policy.root).replace("\\", "/"),
                    "included": sum(1 for d in self.decisions if d["disposition"] == "include"),
                    "excluded": sum(1 for d in self.decisions if d["disposition"] == "exclude"),
                    "decisions": sorted(self.decisions, key=lambda item: item["path"]),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

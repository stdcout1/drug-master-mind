"""Compound catalog: parse `raw_data.txt`, strip commerce, emit a clean artifact.

`raw_data.txt` is a CMS export and carries affiliate URLs, coupon codes, prices,
and image attribution alongside genuine pharmacology. None of that may reach the
retrieval corpus, so sanitisation is a separate, re-runnable build step and the
clean artifact under `catalog/` is the only thing downstream code reads.

The commerce is confined to six structured fields. The knowledge fields are
almost clean, so filtering is done **by field, not by substring** — a keyword
sweep would destroy real content: "promo" is the stem of "promotes", "order"
appears in "an order of magnitude", and "Per vendor blend concentrations (50mcg
Clenbuterol + 5mg Yohimbine HCl per mL)" is a legitimate dosing caveat on 29
blend products.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

# Vendor, pricing, and image-attribution carriers. Dropped wholesale.
COMMERCE_FIELDS = ("outlets", "price", "priceSize", "imageCredit", "imageCreditHref", "structure")

# Knowledge fields, in the order they are rendered for indexing.
KNOWLEDGE_FIELDS = (
    ("use", "Use"),
    ("mechanism", "Mechanism"),
    ("dosage", "Dosage"),
    ("sideEffects", "Side effects"),
    ("notes", "Notes"),
)

# Placeholders the CMS uses for "nothing here".
SENTINEL = re.compile(r"^\s*(?:NA|N/?A|None|-|--|—)\.?\s*$", re.IGNORECASE)

# CMS bookkeeping about where a structure image came from.
#
# These notes mix real content with image-sourcing chatter in one string, e.g.
# "A hydrolysate mixture rather than a single defined molecule, so no
# single-structure image applies." The composition fact must survive; the image
# clause must not. So the scrub works at two levels: drop whole sentences that
# are purely bookkeeping, then strip a trailing bookkeeping clause off a
# sentence that also says something real.
#
# Sentences are split on a period followed by whitespace, which deliberately
# does NOT split inside a domain name like "umbrellalabs.is".
SENTENCE_SPLIT = re.compile(r"(?<=\.)\s+")

ARTIFACT_SENTENCE = re.compile(
    r"^\s*(?:no listing found on|no reliable structure image|structure image is still)",
    re.IGNORECASE,
)

ARTIFACT_TAIL = re.compile(
    r"(?:[,;]|\s+[-–—]{1,2})\s*(?:and\s+|so\s+)?"
    r"(?:no\s+(?:reliable\s+)?[\w-]*\s*structure\s+image\b|none is set\b)[^.]*\.?\s*$",
    re.IGNORECASE,
)

# Promotional language in the stack articles. Paragraph-scoped: a paragraph that
# names a coupon code or a shipping charge is an advertisement, not knowledge.
PROMO_PARAGRAPH = re.compile(
    r"\buse code\b|\bcoupon\b|%\s*off\b|\bfree shipping\b|\$\d+\s*shipping\b"
    r"|\bwarehouse\b.*\bship|\bship\b.*\bwarehouse\b",
    re.IGNORECASE,
)

# Aliases too short or too generic to identify a compound on their own.
MIN_ALIAS_LENGTH = 3


def parse_raw(text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Read the three concatenated JSON arrays in `raw_data.txt`.

    The file is not valid JSON as a whole — it is three arrays written one after
    another — so it is decoded incrementally.
    """
    decoder = json.JSONDecoder()
    values: list[Any] = []
    index = 0
    while index < len(text):
        while index < len(text) and text[index] not in "[{":
            index += 1
        if index >= len(text):
            break
        try:
            value, end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            index += 1
            continue
        values.append(value)
        index += end

    arrays = [value for value in values if isinstance(value, list)]
    if len(arrays) < 3:
        raise ValueError(f"expected 3 JSON arrays in the catalog, found {len(arrays)}")
    compounds = [item for item in arrays[0] if isinstance(item, dict)]
    stacks = [item for item in arrays[1] if isinstance(item, dict)]
    categories = [str(item) for item in arrays[2] if isinstance(item, str)]
    return compounds, stacks, categories


def clean_text(value: Any) -> str:
    """Collapse whitespace and treat CMS sentinels as absent."""
    if not isinstance(value, str):
        return ""
    collapsed = " ".join(value.split())
    return "" if SENTINEL.match(collapsed) else collapsed


def clean_list(value: Any) -> list[str]:
    """Deduplicate case-insensitively while preserving order.

    Never splits on any delimiter: `CRL-40,940`, `CRL-40,941`, and
    `2,4-Dinitrophenol` are single aliases containing commas.
    """
    if not isinstance(value, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = " ".join(str(item).split())
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            out.append(text)
    return out


def scrub_image_notes(text: str) -> tuple[str, list[str]]:
    """Strip structure-image bookkeeping, keeping any real content around it."""
    if not text:
        return text, []
    kept: list[str] = []
    removed: list[str] = []
    for sentence in SENTENCE_SPLIT.split(text):
        stripped = sentence.strip()
        if not stripped:
            continue
        if ARTIFACT_SENTENCE.match(stripped):
            removed.append(stripped)
            continue
        trimmed = ARTIFACT_TAIL.sub("", stripped).strip()
        if trimmed != stripped:
            removed.append(stripped[len(trimmed):].strip())
        if trimmed:
            # Re-terminate a sentence whose closing punctuation went with the clause.
            kept.append(trimmed if trimmed[-1] in ".!?" else trimmed + ".")
    return " ".join(" ".join(kept).split()), removed


@dataclass
class CatalogRecord:
    slug: str
    catalog_id: str
    name: str
    category: str = ""
    subcategory: str = ""
    aliases: list[str] = field(default_factory=list)
    ambiguous_aliases: list[str] = field(default_factory=list)
    attributes: list[str] = field(default_factory=list)
    use: str = ""
    mechanism: str = ""
    dosage: str = ""
    side_effects: str = ""
    notes: str = ""
    form: str = ""
    variant_of_slug: str = ""

    def knowledge_fields(self) -> list[tuple[str, str, str]]:
        """`(field, label, text)` for every non-empty knowledge field."""
        values = {
            "use": self.use,
            "mechanism": self.mechanism,
            "dosage": self.dosage,
            "sideEffects": self.side_effects,
            "notes": self.notes,
        }
        return [(key, label, values[key]) for key, label in KNOWLEDGE_FIELDS if values[key]]

    @property
    def has_knowledge(self) -> bool:
        return bool(self.knowledge_fields())

    def as_record(self) -> dict[str, Any]:
        """Canonical serialisation. Empty values are omitted, not emitted as ""."""
        record: dict[str, Any] = {"id": self.catalog_id, "slug": self.slug, "name": self.name}
        for key, value in (
            ("category", self.category),
            ("subcategory", self.subcategory),
            ("aliases", self.aliases),
            ("ambiguous_aliases", self.ambiguous_aliases),
            ("attributes", self.attributes),
            ("form", self.form),
            ("variantOf", self.variant_of_slug),
            ("use", self.use),
            ("mechanism", self.mechanism),
            ("dosage", self.dosage),
            ("sideEffects", self.side_effects),
            ("notes", self.notes),
        ):
            if value:
                record[key] = value
        return record

    def as_context(self, known_categories: list[str]) -> dict[str, Any]:
        """The `drafts/catalog-context/<slug>.json` shape.

        `rag_pipeline.resolve_aliases()` reads `name` and `aliases` from this.
        """
        return {**self.as_record(), "known_categories": known_categories}


@dataclass
class CatalogStack:
    slug: str
    title: str
    dek: str = ""
    category: str = ""
    paragraphs: list[str] = field(default_factory=list)

    def as_record(self) -> dict[str, Any]:
        record = {"slug": self.slug, "title": self.title, "paragraphs": self.paragraphs}
        if self.dek:
            record["dek"] = self.dek
        if self.category:
            record["category"] = self.category
        return record


@dataclass
class CatalogBuild:
    records: list[CatalogRecord] = field(default_factory=list)
    stacks: list[CatalogStack] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    source_sha256: str = ""
    dropped_fields: dict[str, int] = field(default_factory=dict)
    scrubbed_notes: list[dict[str, str]] = field(default_factory=list)
    dropped_paragraphs: list[dict[str, str]] = field(default_factory=list)
    alias_collisions: dict[str, list[str]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def by_slug(self) -> dict[str, CatalogRecord]:
        return {record.slug: record for record in self.records}

    def report(self) -> dict[str, Any]:
        return {
            "generated_at": datetime.now(UTC).isoformat(),
            "source_sha256": self.source_sha256,
            "compounds": len(self.records),
            "stacks": len(self.stacks),
            "categories": len(self.categories),
            "dropped_commerce_fields": self.dropped_fields,
            "scrubbed_notes": self.scrubbed_notes,
            "dropped_stack_paragraphs": self.dropped_paragraphs,
            "alias_collisions": self.alias_collisions,
            "compounds_without_knowledge": [
                record.slug for record in self.records if not record.has_knowledge
            ],
            "warnings": self.warnings,
        }


def _alias_collisions(records: Iterable[CatalogRecord]) -> dict[str, list[str]]:
    """Names and aliases claimed by more than one compound.

    `ala` is both alpha-linolenic acid (flax seed oil) and alpha-lipoic acid —
    chemically unrelated. Left in the entity-matching channel it would pull one
    compound's passages into the other's report.
    """
    owners: dict[str, set[str]] = {}
    for record in records:
        for term in [record.name, *record.aliases]:
            owners.setdefault(term.lower(), set()).add(record.slug)
    return {
        term: sorted(slugs) for term, slugs in sorted(owners.items()) if len(slugs) > 1
    }


def sanitize(
    compounds: list[dict[str, Any]],
    stacks: list[dict[str, Any]],
    categories: list[str],
    *,
    source_sha256: str = "",
) -> CatalogBuild:
    build = CatalogBuild(categories=list(categories), source_sha256=source_sha256)
    dropped: dict[str, int] = {}
    id_to_slug: dict[str, str] = {}

    for raw in compounds:
        slug = clean_text(raw.get("slug"))
        if not slug:
            build.warnings.append(f"record without a slug skipped: {raw.get('id')!r}")
            continue
        for name in COMMERCE_FIELDS:
            if raw.get(name):
                dropped[name] = dropped.get(name, 0) + 1

        notes, removed = scrub_image_notes(clean_text(raw.get("notes")))
        if removed:
            build.scrubbed_notes.append({"slug": slug, "removed": " ".join(removed)})

        catalog_id = clean_text(raw.get("id"))
        record = CatalogRecord(
            slug=slug,
            catalog_id=catalog_id,
            name=clean_text(raw.get("name")) or slug,
            category=clean_text(raw.get("category")),
            subcategory=clean_text(raw.get("subcategory")),
            aliases=clean_list(raw.get("aliases")),
            attributes=clean_list(raw.get("attributes")),
            use=clean_text(raw.get("use")),
            mechanism=clean_text(raw.get("mechanism")),
            dosage=clean_text(raw.get("dosage")),
            side_effects=clean_text(raw.get("sideEffects")),
            notes=notes,
            # Truthiness, not key presence: 18 records carry `variantOf` but only
            # 11 have a value.
            form=clean_text(raw.get("form")),
            variant_of_slug=clean_text(raw.get("variantOf")),
        )
        if catalog_id:
            id_to_slug[catalog_id] = slug
        build.records.append(record)

    # `variantOf` holds a catalog id; resolve it to the parent's slug.
    for record in build.records:
        if record.variant_of_slug:
            record.variant_of_slug = id_to_slug.get(record.variant_of_slug, "")

    build.alias_collisions = _alias_collisions(build.records)
    for record in build.records:
        safe, ambiguous = [], []
        for alias in record.aliases:
            key = alias.lower()
            if len(alias) < MIN_ALIAS_LENGTH or key in build.alias_collisions:
                ambiguous.append(alias)
            else:
                safe.append(alias)
        record.aliases, record.ambiguous_aliases = safe, ambiguous

    for raw in stacks:
        slug = clean_text(raw.get("slug"))
        if not slug:
            continue
        body = raw.get("body")
        paragraphs: list[str] = []
        for index, item in enumerate(body if isinstance(body, list) else []):
            text = " ".join(str(item).split())
            if not text:
                continue
            if PROMO_PARAGRAPH.search(text):
                build.dropped_paragraphs.append(
                    {"slug": slug, "index": str(index), "text": text[:300]}
                )
                continue
            paragraphs.append(text)
        build.stacks.append(
            CatalogStack(
                slug=slug,
                title=clean_text(raw.get("title")) or slug,
                dek=clean_text(raw.get("dek")),
                category=clean_text(raw.get("category")),
                paragraphs=paragraphs,
            )
        )

    build.dropped_fields = dropped
    if build.scrubbed_notes and not 1 <= len(build.scrubbed_notes) <= 25:
        # A scrub regex that suddenly matches far more than the known CMS
        # artifacts is destroying real content silently.
        build.warnings.append(
            f"note scrub matched {len(build.scrubbed_notes)} records, outside the expected 1-25"
        )
    return build


def build_from_file(path: Path) -> CatalogBuild:
    raw = path.read_bytes()
    compounds, stacks, categories = parse_raw(raw.decode("utf-8"))
    return sanitize(
        compounds, stacks, categories, source_sha256=hashlib.sha256(raw).hexdigest()
    )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def write_outputs(build: CatalogBuild, *, catalog_dir: Path, context_dir: Path | None) -> dict[str, int]:
    _write_json(catalog_dir / "compounds.json", [r.as_record() for r in build.records])
    _write_json(catalog_dir / "stacks.json", [s.as_record() for s in build.stacks])
    _write_json(catalog_dir / "categories.json", build.categories)
    _write_json(catalog_dir / "build-report.json", build.report())

    written = 0
    if context_dir is not None:
        for record in build.records:
            _write_json(context_dir / f"{record.slug}.json", record.as_context(build.categories))
            written += 1
    return {"compounds": len(build.records), "stacks": len(build.stacks), "contexts": written}


def load_catalog(catalog_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Read the clean artifact. Downstream code uses this, never `raw_data.txt`."""
    def read(name: str, fallback: Any) -> Any:
        path = catalog_dir / name
        if not path.is_file():
            return fallback
        return json.loads(path.read_text(encoding="utf-8"))

    return read("compounds.json", []), read("stacks.json", []), read("categories.json", [])

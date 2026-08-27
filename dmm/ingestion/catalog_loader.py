"""Index the clean compound catalog as a corpus source.

Reads `catalog/compounds.json` and `catalog/stacks.json` — never `raw_data.txt`,
so vendor copy cannot reach the corpus even if this module is called directly.

The catalog is what makes a bulk run possible at all. Half the 434 compounds are
never named in the transcripts, and for many of those their catalog entry is the
only thing the corpus knows about them.

Two shaping decisions matter for retrieval:

* Each knowledge field becomes its own unit, labelled, so a retrieved passage is
  traceable to `mechanism` rather than to an undifferentiated blob. Records are
  short — median 614 characters across all fields — so most compounds still
  yield exactly one chunk, and the seven that exceed the chunk size split
  naturally rather than through a special case.
* The embedding header names the compound. A catalog `mechanism` sentence
  frequently never repeats the compound's name ("Non-selective beta-2 adrenergic
  agonist that drives thermogenesis..."), which leaves it nearly unembeddable on
  its own — the same problem transcript pronouns cause.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

from dmm.ingestion.source import CATALOG, CATALOG_STACK, SourceDocument, Unit, UnitGroup

FIELD_LABELS = {
    "use": "Use",
    "mechanism": "Mechanism",
    "dosage": "Dosage",
    "sideEffects": "Side effects",
    "notes": "Notes",
}
FIELD_ORDER = ("use", "mechanism", "dosage", "sideEffects", "notes")


def _digest(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def compound_document(
    record: dict[str, Any], path: Path, by_slug: dict[str, dict[str, Any]]
) -> SourceDocument | None:
    """One compound record as an indexable document."""
    slug = str(record.get("slug") or "")
    if not slug:
        return None

    units: list[Unit] = []
    for field in FIELD_ORDER:
        text = str(record.get(field) or "").strip()
        if text:
            units.append(
                Unit(id=field, text=f"{FIELD_LABELS[field]}: {text}", meta={"field": field})
            )
    if not units:
        return None

    name = str(record.get("name") or slug)
    aliases = [str(item) for item in (record.get("aliases") or [])]
    category = str(record.get("category") or "")

    # A variant ("Selank Aerosol Kit") defers to its parent in its own prose, so
    # it is indexed under the parent's identity: same entity terms, parent named
    # in the embedding header. It keeps its own source_id so the manifest can
    # track it as its own file, but nothing treats it as a separate compound.
    # The sanitiser resolves `variantOf` to the parent's slug, not its id.
    parent = by_slug.get(str(record.get("variantOf") or ""))
    entity_names = [name, *aliases]
    if parent:
        parent_name = str(parent.get("name") or "")
        entity_names = [parent_name, name, *aliases, *[str(a) for a in (parent.get("aliases") or [])]]
        header_name = f"{parent_name}, {name}"
    else:
        header_name = name

    header_parts = [header_name]
    if category:
        header_parts.append(f"({category})")
    if aliases:
        header_parts.append("also called " + ", ".join(aliases[:4]))

    metadata = {
        "slug": slug,
        "catalog_id": str(record.get("id") or ""),
        "category": category,
        "subcategory": str(record.get("subcategory") or ""),
        "attributes": [str(item) for item in (record.get("attributes") or [])],
        "aliases": aliases,
    }
    if parent:
        metadata["variant_of"] = str(parent.get("slug") or "")

    return SourceDocument(
        source_id=f"catalog:{slug}",
        source_type=CATALOG,
        path=path,
        sha256=_digest(record),
        title=name,
        url="",
        groups=[
            UnitGroup(
                units=units,
                embed_header=" ".join(header_parts),
                label="compound catalog",
            )
        ],
        metadata=metadata,
        drugs=[value for value in dict.fromkeys(entity_names) if value],
        topics=[value for value in (category, metadata["subcategory"]) if value],
    )


def stack_document(record: dict[str, Any], path: Path) -> SourceDocument | None:
    """One multi-compound protocol article.

    These carry cross-compound stacking reasoning that no single compound record
    holds, which makes them disproportionately useful for interaction sections.
    """
    slug = str(record.get("slug") or "")
    paragraphs = [str(item).strip() for item in (record.get("paragraphs") or []) if str(item).strip()]
    if not slug or not paragraphs:
        return None

    title = str(record.get("title") or slug)
    dek = str(record.get("dek") or "")
    units = [
        Unit(id=f"p{index:03d}", text=text, meta={"paragraph_index": index})
        for index, text in enumerate(paragraphs)
    ]
    return SourceDocument(
        source_id=f"catalog:stack/{slug}",
        source_type=CATALOG_STACK,
        path=path,
        sha256=_digest(record),
        title=title,
        url="",
        groups=[UnitGroup(units=units, embed_header=f"{title}. {dek}".strip(), label="protocol article")],
        metadata={"slug": slug, "stack_category": str(record.get("category") or ""), "dek": dek},
        topics=[value for value in (str(record.get("category") or ""),) if value],
    )


class CatalogLoader:
    """Adapts the clean catalog artifact to the shared loader protocol."""

    source_type = CATALOG

    def __init__(self, catalog_dir: Path, *, include_stacks: bool = True) -> None:
        self.catalog_dir = catalog_dir
        self.include_stacks = include_stacks

    def _read(self, name: str) -> list[dict[str, Any]]:
        path = self.catalog_dir / name
        if not path.is_file():
            return []
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []

    def iter_documents(self) -> Iterator[tuple[Path, SourceDocument | None, str | None]]:
        compounds_path = self.catalog_dir / "compounds.json"
        compounds = self._read("compounds.json")
        if not compounds and not compounds_path.is_file():
            yield compounds_path, None, (
                f"catalog not built: {compounds_path} is missing. "
                "Run `python rag_pipeline.py catalog` first."
            )
            return

        by_slug = {str(record.get("slug")): record for record in compounds if record.get("slug")}
        for record in compounds:
            document = compound_document(record, compounds_path, by_slug)
            if document is None:
                yield compounds_path, None, f"catalog record {record.get('slug')!r} has no usable content"
            else:
                yield compounds_path, document, None

        if self.include_stacks:
            stacks_path = self.catalog_dir / "stacks.json"
            for record in self._read("stacks.json"):
                document = stack_document(record, stacks_path)
                if document is not None:
                    yield stacks_path, document, None

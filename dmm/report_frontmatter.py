"""Reading a generated report's frontmatter.

The frontmatter is the contract between this repository and whatever consumes
the reports, and that consumer does not live here. This module is the reference
implementation of the reading half: what the keys are, what a missing one means,
and what a backend can rely on being present.

Four schema versions are in circulation and all four must work.

*Schema 3* is every report generated before structured metadata existed. It has
``schema_version``, ``name``, ``generic_name``, ``aliases`` and three empty
placeholders. It carries no ``esters`` key at all.

*Schema 4* adds the structured block, four of whose eleven keys were declared
ahead of their extractors and are always ``[]``.

*Schema 5* fills two of those four and removes the other two. Every key it
carries has an extractor behind it.

*Schema 6* removes ``lab_interferences`` and adds two volume units to the dose
vocabulary. The removed key is the different case: v4's two were empty in every
document ever written, and this one was genuinely populated on two reports.

``read`` normalises all four into the same dictionary, so a consumer never
branches on the version and never has to regenerate an old report before it can
be read. A schema-3 document reads back with ``esters == []``, which is the same
value a schema-5 metformin report has — and that is correct in both cases,
because neither one carries ester metadata. What it never means is "this compound
has no esters"; it means this document does not record any.

The removed keys are why ``normalize`` carrying unrecognised keys through matters
rather than being a nicety. Of the reports on disk 22 are v4 and 10 are v5: a v4
document keeps ``reported_concentrations`` and ``source_disagreements``, and a v5
document keeps ``lab_interferences``, until each is regenerated. Dropping them
would make this reader lossy against the documents it exists to read.

``lab_interferences`` is the one that would actually lose information, which is
worth stating plainly because it is the case a future tidy-up will be tempted by:
two v5 reports carry a real grounded entry under that key. On a v6 report the
same fact is an ``assay_interference`` concern under the ``endocrine`` risk
domain, so a consumer wanting it across both has to read both places.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

from dmm.generation.metadata import METADATA_FIELDS

# The frontmatter keys that predate structured metadata.
BASE_FIELDS: tuple[str, ...] = (
    "name",
    "generic_name",
    "aliases",
    "drug_classes",
    "cas_number",
    "atc_code",
)

_STRING_FIELDS = frozenset({"name", "generic_name", "cas_number", "atc_code"})
_MAPPING_FIELDS = frozenset({"primary_formulation"})

DELIMITER = "---"


def split(markdown: str) -> tuple[dict[str, Any], str]:
    """Separate the YAML block from the body.

    A document with no frontmatter is not an error: it yields an empty mapping
    and its own text, so a hand-authored draft can be passed through this
    without special-casing.
    """
    text = str(markdown)
    if not text.startswith(DELIMITER):
        return {}, text
    lines = text.splitlines(keepends=True)
    for index in range(1, len(lines)):
        if lines[index].strip() == DELIMITER:
            block = "".join(lines[1:index])
            body = "".join(lines[index + 1 :])
            try:
                loaded = yaml.safe_load(block)
            except yaml.YAMLError:
                return {}, text
            return (loaded if isinstance(loaded, dict) else {}), body.lstrip("\n")
    return {}, text


def read(markdown: str) -> tuple[dict[str, Any], str]:
    """Parse a report into normalised frontmatter and its body."""
    raw, body = split(markdown)
    return normalize(raw), body


def read_file(path: Path) -> tuple[dict[str, Any], str]:
    return read(Path(path).read_text(encoding="utf-8"))


def normalize(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Fill in what a document does not carry, without inventing anything.

    Every structured key ends up present with an empty value, which is what lets
    a consumer write ``document["reported_dosing"]`` against a schema-3 report
    from last month and a schema-4 report from this morning alike.
    """
    raw = raw if isinstance(raw, Mapping) else {}
    record: dict[str, Any] = {"schema_version": _version(raw.get("schema_version"))}

    for field in BASE_FIELDS:
        value = raw.get(field)
        if field in _STRING_FIELDS:
            record[field] = str(value) if value is not None else ""
        else:
            record[field] = list(value) if isinstance(value, list) else []

    for field in METADATA_FIELDS:
        value = raw.get(field)
        if field in _MAPPING_FIELDS:
            record[field] = dict(value) if isinstance(value, Mapping) else {}
        else:
            record[field] = list(value) if isinstance(value, list) else []

    # Anything a future schema adds is carried through rather than dropped, so
    # this reader does not have to be the newest thing in the room to be useful.
    for key, value in raw.items():
        record.setdefault(key, value)
    return record


def _version(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def render(mapping: Mapping[str, Any]) -> str:
    """Serialise a frontmatter mapping into the block a report opens with.

    ``yaml.safe_dump`` rather than string concatenation, because the fields are
    no longer all short and safe: a compound name containing a quotation mark
    used to produce a document that did not parse, and a ``generic_name`` of
    ``no`` or ``on`` would have read back as a boolean. Insertion order is
    preserved, so the block still reads top to bottom the way it was written.
    """
    block = yaml.safe_dump(
        dict(mapping),
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
        width=100,
    )
    return f"{DELIMITER}\n{block}{DELIMITER}\n"

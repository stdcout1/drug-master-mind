"""Known Whisper misspellings of compound names, corrected before chunking.

``transcript_loader`` is deliberately read-only -- "the original text stays the
corpus of record" -- so this is a separate, explicit step the indexer applies
to a transcript document's units after loading and before ``chunk_document``,
never to the files under ``transcripts/`` themselves. A rerun with an
unchanged source file is still skipped by its unchanged ``sha256`` (computed
from the file, not from this correction's output), so a source already
indexed needs `ingest --force` to pick up an entry added here.

Every entry is a misspelling actually found downstream of ingestion, not a
guess: `trembolone` reached 21 accepted dosing quotations across the corpus,
`ketoifen` 11, `fluoxymestralone` 8, and the corrections list in
`work/audit_report.py`'s own counting corroborates the same handful of names.
Two are the more direct cost of this class of error: a `boldenone` dosing
quotation attributed to "'climbutrol.', not to this compound" and one
attributed to "'serostim or something.', not to this compound" were both
refused by `metadata_grounding` rather than published wrong -- correct
behaviour, but it means every one of these misspellings was previously a
grounding rejection this file exists to prevent, not merely a spelling issue
downstream reports carried silently.

This is not the catalog's alias system in `config/metadata_objectives.yaml`.
An alias is a second real name a source uses for a compound -- "Tren",
"Winstrol". A misspelling here is not a name anyone chose; it is a
transcription error, and correcting it does not touch which names a report
may call a compound by.
"""

from __future__ import annotations

import re

from dmm.ingestion.source import TRANSCRIPT, SourceDocument, Unit, UnitGroup

# (misspelling, correction). Case-insensitive, whole-word; the corrected
# spelling takes the casing of whichever letter the misspelling led with, so a
# sentence-initial "Trembolone" corrects to "Trenbolone" rather than losing
# its capital.
ASR_CORRECTIONS: tuple[tuple[str, str], ...] = (
    ("trembolone", "trenbolone"),
    ("ketoifen", "ketotifen"),
    ("fluoxymestralone", "fluoxymesterone"),
    ("climbutrol", "clenbuterol"),
    ("clembutrol", "clenbuterol"),
    ("primobolin", "primobolan"),
    ("primabolin", "primobolan"),
    ("methanolone anentate", "methenolone enanthate"),
    ("boldanone-deculinate", "boldenone undecylenate"),
    ("boldanone deculinate", "boldenone undecylenate"),
)


def _cased(replacement: str, matched: str) -> str:
    if matched[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def _pattern(misspelling: str) -> re.Pattern[str]:
    return re.compile(rf"\b{re.escape(misspelling)}\b", re.IGNORECASE)


_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (_pattern(wrong), right) for wrong, right in ASR_CORRECTIONS
)


def correct_asr_errors(text: str) -> str:
    """Fix known ASR misspellings of compound names in one unit of text."""
    for pattern, replacement in _RULES:
        text = pattern.sub(lambda m: _cased(replacement, m.group(0)), text)
    return text


def correct_document(document: SourceDocument) -> SourceDocument:
    """A copy of ``document`` with known ASR misspellings corrected.

    Transcript units only -- wiki pages and catalog records are already clean
    prose, and applying a transcript-specific correction list to them is
    scope this fix has no evidence for.
    """
    if document.source_type != TRANSCRIPT:
        return document
    document.groups = [
        UnitGroup(
            units=[
                Unit(id=unit.id, text=correct_asr_errors(unit.text), meta=unit.meta)
                for unit in group.units
            ],
            metadata=group.metadata,
            embed_header=group.embed_header,
            label=group.label,
        )
        for group in document.groups
    ]
    return document

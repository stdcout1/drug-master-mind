"""Grounding a planned factual detail in the retrieved corpus.

The organizer may paraphrase, but it may not invent. Every detail it promotes
into the writing plan has to point at evidence and quote text that is actually
there. This module is the check that decides. It runs on strings, makes no model
call, and answers the same way twice.

Three tests, applied in order:

* the quoted span appears in the evidence it cites, after normalisation that
  forgives markdown emphasis, smart punctuation and whitespace, and after a
  token fallback that forgives a transcription wobble;
* every number in the detail appears in the evidence, with word-numbers and
  digits treated as the same number -- a transcript saying "eight days" grounds
  a detail written as "approximately 8 days", which is the case this exists for;
* enough of the detail's vocabulary comes from the evidence that the wording
  cannot have been supplied from the model's own knowledge of the drug class.

The third is a backstop and is deliberately loose. Neither the span test nor
the number test notices that "repeated administration causes accumulation" has
been promoted as "repeated dosing reaches steady state over the course of a
cycle": the span is real and neither phrase carries a number. The corpus
contains neither "steady" nor "state", and the overlap floor is what catches
that. It cannot be tightened into a general paraphrase detector, because a
paraphrase is defined by using different words -- see DEFAULT_TERM_OVERLAP for
what happened when it was.

Spans are matched against a chunk's stored neighbouring context as well as its
retrieved text, because that context is verbatim corpus material from the same
source document under the same chunk and source IDs. They are never matched
against PED.md, which is audience context and is never an Evidence object -- the
guard is structural, not a rule a prompt has to remember.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from dmm.retrieval.hybrid_retriever import Evidence
from dmm.retrieval.text import content_terms, tokenize

# A span shorter than this matches too much to mean anything. "days" appearing
# somewhere in a 1,400-character chunk is not evidence that the chunk says what
# the detail says.
MIN_SPAN_CHARS = 8

# Share of a span's own tokens that must appear in the evidence for the token
# fallback to accept it. The fallback exists for Whisper's phonetic renderings
# ("tremolone", "Trimbalone"), not to let a loosely related sentence pass.
SPAN_TOKEN_THRESHOLD = 0.85

# Share of the detail's vocabulary that must come from the cited evidence.
#
# This is a backstop, not the main gate: span matching and numeric agreement are
# what a claim mostly has to get past. Its one job is to catch a detail whose
# wording has left the corpus behind entirely, and it is set from the measured
# gap between the two populations rather than by taste. On the trenbolone
# pharmacokinetics section:
#
#   12%  "repeated dosing reaches steady state over the course of a cycle",
#        cited to a passage that says only "repeated administration causes
#        accumulation" -- the corpus contains neither "steady" nor "state"
#   31%  "does not aromatize into estrogen because its C9-C10 double bond
#        prevents..." -- the wiki says "no aromatization can occur"; a real
#        paraphrase whose connectives are simply the organizer's own
#   44%  a cross-reactivity claim paraphrasing the ECLIA passage
#   56%  a half-life claim paraphrasing a transcript that states the figure
#
# A paraphrase uses different words; that is what a paraphrase is. At 0.5 all
# three of the grounded ones were discarded. Only the first is an overreach, and
# it is not close to the others.
DEFAULT_TERM_OVERLAP = 0.25

_NUMBER_WORDS: dict[str, str] = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
    "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40",
    "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80",
    "ninety": "90", "hundred": "100",
}

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
# A number, or a range or ratio of numbers joined by a dash, a slash, or "to".
_EXPRESSION = re.compile(r"\d+(?:\.\d+)?(?:\s*(?:[-/]|to)\s*\d+(?:\.\d+)?)*")
_WORD = re.compile(r"[a-z]+")
_EMPHASIS = re.compile(r"[*_" + chr(96) + r"]+")
_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")
_QUOTES: dict[int, str] = {
    **dict.fromkeys(map(ord, "‘’‛′"), "'"),
    **dict.fromkeys(map(ord, "“”‟″"), '"'),
    ord("…"): "...",
}
# Everything that is not a letter, a digit, or part of how a number is written.
_NOISE = re.compile(r"[^a-z0-9./\-:%\s]")


def normalize(text: str) -> str:
    """Casefold and strip the ways the same sentence gets written differently.

    Markdown emphasis, smart punctuation and runs of whitespace all differ
    between what a model quotes back and what the payload holds, and none of
    them change what the passage says.
    """
    lowered = unicodedata.normalize("NFKC", str(text)).casefold()
    lowered = lowered.translate(_DASHES).translate(_QUOTES)
    lowered = _EMPHASIS.sub(" ", lowered)
    lowered = _NOISE.sub(" ", lowered)
    return " ".join(lowered.split())


def numeric_values(text: str) -> set[str]:
    """Every number in ``text``, digits and number-words alike.

    ``8``, ``8.0`` and ``eight`` all reduce to ``"8"``, so a detail written in
    digits can be grounded in a transcript that spelled the number out. Ranges
    split into both ends, because a detail may quote either.
    """
    normalized = normalize(text)
    values: set[str] = set()
    for match in _NUMBER.findall(normalized):
        values.add(_canonical(match))
    for word in _WORD.findall(normalized):
        if word in _NUMBER_WORDS:
            values.add(_NUMBER_WORDS[word])
    return values


def with_number_words(text: str) -> str:
    """Normalised text with spelled-out numbers written as digits.

    "one milligram per one pound" becomes "1 milligram per 1 pound", so a caller
    matching a figure against how a source wrote it does not have to care which
    of the two forms a speaker used. Transcripts use both, often in one sentence.
    """
    return _WORD.sub(lambda m: _NUMBER_WORDS.get(m.group(0), m.group(0)), normalize(text))


def number_expressions(text: str, *, words: bool = True) -> set[tuple[str, ...]]:
    """Numbers as they were written, with ranges and ratios kept whole.

    ``2-3 days`` is one expression, not two numbers that happen to be nearby.
    The difference matters when asking whether a written section still says what
    a planned detail said: a section mentioning "2 mg" in one paragraph and
    "3 weeks" in another has not preserved "2-3 days", and a set of loose values
    cannot tell those apart.
    """
    normalized = with_number_words(text) if words else normalize(text)
    found: set[tuple[str, ...]] = set()
    for match in _EXPRESSION.finditer(normalized):
        values = tuple(_canonical(value) for value in _NUMBER.findall(match.group(0)))
        if values:
            found.add(values)
    return found


def _canonical(match: str) -> str:
    try:
        number = float(match)
    except ValueError:
        return match
    return str(int(number)) if number.is_integer() else str(number)


def context_before(item: Evidence) -> str:
    return str(item.payload.get("context_before") or "")


def context_after(item: Evidence) -> str:
    return str(item.payload.get("context_after") or "")


def merged_context(item: Evidence) -> str:
    """A fact stores one pre-joined context string; a chunk stores two."""
    joined = " ".join(part for part in (context_before(item), context_after(item)) if part)
    return joined or str(item.payload.get("context") or "")


def haystack(item: Evidence) -> str:
    """Everything of this item a span may legitimately be quoted from.

    The retrieved passage plus the neighbouring source text stored beside it.
    Both are verbatim corpus material; the context is simply the part retrieval
    did not have to land on for the passage to be useful.
    """
    return " ".join(part for part in (item.text, merged_context(item)) if part)


def _token_overlap(needle: str, hay: str) -> float:
    wanted = tokenize(needle)
    if not wanted:
        return 0.0
    available = set(tokenize(hay))
    return sum(1 for token in wanted if token in available) / len(wanted)


def span_in(span: str, text: str) -> bool:
    """Is ``span`` quoted from ``text``?

    Normalised containment first, which is what an honest quotation produces.
    The token fallback then covers a model that tidied a transcript's phonetic
    spelling while copying it, but only when the span's numbers all survive --
    a paraphrase that drops or changes a figure is not a quotation of it.
    """
    normalized_span = normalize(span)
    if len(normalized_span) < MIN_SPAN_CHARS:
        return False
    normalized_text = normalize(text)
    if normalized_span in normalized_text:
        return True
    if not numeric_values(span) <= numeric_values(text):
        return False
    return _token_overlap(span, text) >= SPAN_TOKEN_THRESHOLD


@dataclass
class GroundedSpan:
    """One verified quotation and where in the evidence item it was found."""

    text: str
    evidence_id: str
    # "text" when the span came from the retrieved passage, "context" when it
    # came from the neighbouring source material stored beside it. Both are
    # corpus text; the distinction is what makes hydration auditable.
    origin: str

    def as_dict(self) -> dict[str, Any]:
        return {"text": self.text, "evidence_id": self.evidence_id, "origin": self.origin}


@dataclass
class KeyDetail:
    """A factual commitment the organizer promoted into the writing plan."""

    detail: str
    evidence_ids: list[str] = field(default_factory=list)
    spans: list[GroundedSpan] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "detail": self.detail,
            "evidence_ids": self.evidence_ids,
            "supporting_spans": [span.as_dict() for span in self.spans],
        }

    def span_texts(self) -> list[str]:
        return [span.text for span in self.spans]


def _rejection(detail: str, ids: Sequence[str], reason: str) -> dict[str, Any]:
    return {"detail": detail, "evidence_ids": list(ids), "reason": reason}


# Enough morphology to stop a paraphrase being read as an invention. Measured on
# a real rejection: the wiki says "no estrogenic activity" and "no aromatization
# can occur", the organizer wrote "does not aromatize into estrogen", and an
# exact-term comparison scored that 19% and threw away a claim the corpus
# plainly supports. Deliberately cruder than a real stemmer -- an over-merge
# accepts a claim that span matching and numeric agreement have already passed,
# while an under-merge silently discards a good one.
_SUFFIXES = (
    "ization", "isation", "ational", "ation", "ition", "izing", "ising",
    "ized", "ised", "ible", "able", "ize", "ise", "ings", "ing", "ical",
    "edly", "ally", "ies", "ion", "ed", "al", "ic", "s",
)


def _stem(token: str) -> str:
    if not token.isalpha() or len(token) <= 3:
        return token
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def stemmed_terms(text: str) -> set[str]:
    """Content terms, collapsed across the endings English puts on them.

    Identifiers keep their exact form: ``igf-1`` and ``2-3`` are not words and
    must not be filed down into something that matches more loosely.
    """
    return {_stem(term) for term in content_terms(text)}


def _term_overlap(detail: str, grounding: str) -> float:
    wanted = stemmed_terms(detail)
    if not wanted:
        return 1.0
    available = stemmed_terms(grounding)
    return len(wanted & available) / len(wanted)


def _strings(value: Any, limit: int = 8) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        text = " ".join(str(item).split())
        if text:
            out.append(text)
        if len(out) >= limit:
            break
    return out


def labels(value: Any, limit: int = 8) -> list[str]:
    """Evidence labels from a model-supplied list.

    The brackets are stripped because a model asked for ``E12`` routinely answers
    ``[E12]``, having just read forty-five items rendered with them, and throwing
    away an otherwise grounded claim over that is not a standard worth holding.
    """
    return [text.strip("[]") for text in _strings(value, limit=limit)]


# The private spelling this module has always used internally.
_labels = labels


def validate_detail(
    raw: Mapping[str, Any],
    by_label: Mapping[str, Evidence],
    *,
    min_term_overlap: float = DEFAULT_TERM_OVERLAP,
    max_spans: int = 4,
) -> tuple[KeyDetail | None, dict[str, Any] | None]:
    """Verify one organizer-proposed detail against the evidence it cites.

    Returns the detail with its surviving spans, or ``None`` and a record of why
    it was dropped. Dropping is deliberate: an ungrounded detail leaves the plan,
    the evidence behind it is untouched, and the writer still receives every item
    retrieval found. A bad promotion costs a promotion, not a section.
    """
    detail = " ".join(str(raw.get("detail") or raw.get("claim") or "").split())
    cited = [
        identifier for identifier in _labels(raw.get("evidence_ids")) if identifier in by_label
    ]
    if not detail:
        return None, None
    if not cited:
        return None, _rejection(detail, _labels(raw.get("evidence_ids")), "no valid evidence cited")

    spans: list[GroundedSpan] = []
    for candidate in _strings(raw.get("supporting_spans")):
        for identifier in cited:
            item = by_label[identifier]
            if span_in(candidate, item.text):
                spans.append(GroundedSpan(candidate, identifier, "text"))
                break
            if span_in(candidate, merged_context(item)):
                spans.append(GroundedSpan(candidate, identifier, "context"))
                break
        if len(spans) >= max_spans:
            break
    if not spans:
        return None, _rejection(detail, cited, "no supporting span appears in the cited evidence")

    # From here the detail is judged against the evidence it cites rather than
    # against the spans alone: the organizer is allowed to paraphrase, so long
    # as what it is paraphrasing is there.
    grounding = " ".join(haystack(by_label[identifier]) for identifier in cited)

    missing = sorted(numeric_values(detail) - numeric_values(grounding))
    if missing:
        return None, _rejection(
            detail, cited, f"numbers not present in the cited evidence: {', '.join(missing)}"
        )

    overlap = _term_overlap(detail, grounding)
    if overlap < min_term_overlap:
        return None, _rejection(
            detail,
            cited,
            f"only {overlap:.0%} of the wording comes from the cited evidence; "
            "the rest is not in the corpus",
        )

    # Evidence that actually carried a span leads, so the writer sees the item
    # holding the quotation before the others the detail was filed under.
    ordered = list(dict.fromkeys(span.evidence_id for span in spans))
    ordered += [identifier for identifier in cited if identifier not in ordered]
    return KeyDetail(detail=detail, evidence_ids=ordered, spans=spans), None


def validate_details(
    raw: Iterable[Any],
    by_label: Mapping[str, Evidence],
    *,
    min_term_overlap: float = DEFAULT_TERM_OVERLAP,
    max_details: int = 6,
) -> tuple[list[KeyDetail], list[dict[str, Any]]]:
    """Validate a subsection's proposed details, keeping what is grounded."""
    kept: list[KeyDetail] = []
    rejected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in raw or []:
        if not isinstance(entry, Mapping):
            continue
        detail, rejection = validate_detail(entry, by_label, min_term_overlap=min_term_overlap)
        if rejection is not None:
            rejected.append(rejection)
        if detail is None:
            continue
        key = normalize(detail.detail)
        if key in seen:
            continue
        seen.add(key)
        kept.append(detail)
        if len(kept) >= max_details:
            break
    return kept, rejected

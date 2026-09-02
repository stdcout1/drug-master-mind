"""Grounding structured metadata in the retrieved corpus.

The metadata extractor is a language model, and valid JSON is not evidence of
anything. This module is what decides whether an emitted ester, dose, PK figure
or monitoring marker is allowed to reach the frontmatter, and it makes that
decision the same way :mod:`dmm.generation.grounding` decides a `key_detail`:
on strings, with no model call, identically twice.

It reuses that module rather than restating it. ``span_in`` (with its
normalisation and its phonetic-wobble fallback), ``merged_context``,
``haystack``, ``numeric_values`` and ``labels`` all do here exactly what they do
for a promoted detail. What is added is the part a prose claim does not have: a
structured item makes assertions in *fields*, and each field has its own way of
being wrong.

    esters       a name that is not in the cited evidence
    dosing       a number, a unit, or a population the evidence does not support
    PK           a parameter the evidence never named
    monitoring   a marker the evidence never gave a reason to watch

The two gates worth reading the code for are the human-dose gate and the ester
promotion rule.

*The human gate.* Animal literature is legitimate evidence and stays in the
corpus and in the report: a rat study is a perfectly good source for a
toxicology mechanism. It is not a reported human dose. So a dosing entry is
rejected outright when an animal marker appears in the span it quotes, and again
when nothing anywhere in its cited evidence indicates a human. "Unclear" is a
rejection, not a coin flip -- the cost of dropping a real dose is one missing
entry, and the cost of the other mistake is publishing `5 mg/kg/day` as a human
dose because a paper gave it to rats.

*Ester promotion.* An ester enters the metadata only if the corpus names it. A
name that is not in the known vocabulary has to appear across two distinct
sources before it is promoted, which is what stops a single mis-transcription
becoming canonical. The evidence behind a rejected name is untouched and stays
retrievable; only the claim that it is an ester is refused.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from dmm.generation.grounding import (
    DEFAULT_TERM_OVERLAP,
    GroundedSpan,
    haystack,
    labels,
    merged_context,
    normalize,
    number_expressions,
    numeric_values,
    span_in,
    stemmed_terms,
    with_number_words,
)
from dmm.generation.metadata import (
    DOSE_CONTEXTS,
    DOSE_UNITS,
    DURATION_UNITS,
    FREQUENCY_PERIODS,
    LAB_DIRECTIONS,
    RISK_DOMAINS,
    WEIGHT_BASED_DOSE_UNITS,
    Ester,
    Frequency,
    Grounded,
    LabInterference,
    MetadataPolicy,
    MonitoringMarker,
    PK_PARAMETERS,
    PK_UNITS,
    PharmacokineticValue,
    Quantity,
    DoseReport,
    Term,
    display_name,
    normalize_ester_id,
    read_frequency,
    read_quantity,
    strings,
    weekly_amount,
)
from dmm.retrieval.hybrid_retriever import Evidence

# A chemical name written with and without its spaces is one name. Comparing
# with every non-alphanumeric removed is what lets "hexahydrobenzyl carbonate"
# ground an id of "hexahydrobenzylcarbonate" -- and it is only ever used for
# terms long enough that an accidental substring match is implausible.
SQUASH_MIN_CHARS = 6

_ALNUM = re.compile(r"[^a-z0-9]+")

# A model asked for one route routinely answers with two, because the passage
# said two: "intramuscularly or subcutaneously". Splitting on these keeps both
# rather than dropping the value for matching no single vocabulary key, which is
# what happened to every route in the first trenbolone run.
_ROUTE_SPLIT = re.compile(r"\s*(?:/|,|\bor\b|\band\b|\+)\s*", re.IGNORECASE)

# "E12" where a route or a marker name was asked for. Worth its own rejection
# reason: "not a known term" sends a reader hunting through the vocabulary for a
# word that was never proposed.
_EVIDENCE_LABEL = re.compile(r"E\d{1,4}", re.IGNORECASE)

# "per kilogram", "per one pound", "/kg". Read against `with_number_words`
# output, so "per one pound" arrives as "per 1 pound".
_PER_BODY_WEIGHT = re.compile(
    r"(?:/|\bper\s+(?:\d+\s+)?)(?:kg|kilo|kilogram|kilograms|lb|lbs|pound|pounds)\b"
)


def squash(text: str) -> str:
    return _ALNUM.sub("", normalize(text))


def term_in(term: str, text: str) -> bool:
    """Is ``term`` written somewhere in ``text``?

    Whole-token containment first, so "mg" cannot match inside "mgcl". Long
    terms additionally match with punctuation and spacing removed, which is how
    the same ester spelled two ways is recognised as one.

    A word boundary is only required on an end that is alphanumeric. A needle
    such as ``/day`` has punctuation on its left, and demanding a boundary there
    made it unmatchable inside ``5 mg/kg/day`` -- which silently dropped the
    frequency off every per-body-weight dose.

    A needle that starts with a letter may also follow a digit directly, because
    a digit running into letters is a quantity written against its unit and
    nothing else: ``20mg``, ``100mcg``, ``5iu``. That spelling is the majority
    here -- 3,304 glued against 2,222 spaced -- and excluding it meant a dose
    could fail the unit check on evidence that stated the unit plainly. The
    right-hand boundary is untouched, so ``mg`` still cannot match inside
    ``mgcl``, and a needle that starts with a digit still cannot, so ``20`` does
    not match inside ``120``.
    """
    needle = normalize(term)
    if not needle:
        return False
    haystack_text = normalize(text)
    if not any(character.isalnum() for character in needle):
        # A symbol such as "%" has no word boundary at either end, and "50%"
        # would fail a lookbehind on its own digit.
        return needle in haystack_text
    before = r"(?<![a-z])" if needle[0].isalpha() else (
        r"(?<![a-z0-9])" if needle[0].isdigit() else ""
    )
    after = r"(?![a-z0-9])" if needle[-1].isalnum() else ""
    if re.search(rf"{before}{re.escape(needle)}{after}", haystack_text):
        return True
    if len(needle.replace(" ", "")) >= SQUASH_MIN_CHARS:
        return squash(term) in squash(text)
    return False


def any_term_in(terms: Sequence[str], text: str) -> bool:
    return any(term_in(term, text) for term in terms if term)


def _rejection(field: str, value: Any, ids: Sequence[str], reason: str) -> dict[str, Any]:
    return {
        "field": field,
        "value": value,
        "evidence_ids": list(ids),
        "reason": reason,
    }


def _cited(raw: Mapping[str, Any], by_label: Mapping[str, Evidence]) -> list[str]:
    return [
        identifier
        for identifier in labels(raw.get("evidence_ids"), limit=8)
        if identifier in by_label
    ]


# "first sentence ... third sentence", quoted as though it were one. Models do
# this when the two halves make their point together and the middle does not.
_ELLIPSIS = re.compile(r"\s*(?:\.\s*\.\s*\.|\u2026)\s*")


def split_quotation(candidate: str) -> list[str]:
    """One quotation per contiguous fragment.

    Measured: a risk-domain span arrived as "It is also the mechanism behind the
    night sweats women on tamoxifen reliably report. ... But I'd argue it's the
    most likely explanation for the night sweats ... Tren users describe." Both
    halves are really in the passage and two hundred characters of other material
    sit between them, so the joined string is a quotation of nothing --
    ``span_in``'s literal check fails and only its token fallback lets it
    through.

    Splitting is better than refusing, because both fragments are real evidence.
    It also restores something the rest of this module depends on: adjacency. A
    dose reads its amount and its schedule out of one span precisely because a
    span is contiguous source text, and a stitched one could pair a figure from
    one sentence with a frequency from another -- which is the "75 mg/week"
    failure `validate_dose` already guards against, arriving by a different road.
    """
    parts = [" ".join(part.split()) for part in _ELLIPSIS.split(str(candidate or ""))]
    return [part for part in parts if part]


def _grounded_spans(
    raw: Mapping[str, Any],
    cited: Sequence[str],
    by_label: Mapping[str, Evidence],
    *,
    max_spans: int = 3,
) -> list[GroundedSpan]:
    """Verified quotations, matched the way a `key_detail`'s spans are matched.

    A quotation stitched together across an ellipsis becomes one entry per
    fragment, and every fragment has to be found on its own.
    """
    found: list[GroundedSpan] = []
    for raw_candidate in strings(raw.get("supporting_spans"), limit=6):
        for candidate in split_quotation(raw_candidate):
            for identifier in cited:
                item = by_label[identifier]
                if span_in(candidate, item.text):
                    found.append(GroundedSpan(candidate, identifier, "text"))
                    break
                if span_in(candidate, merged_context(item)):
                    found.append(GroundedSpan(candidate, identifier, "context"))
                    break
            if len(found) >= max_spans:
                break
        if len(found) >= max_spans:
            break
    return found


def evidence_text(cited: Sequence[str], by_label: Mapping[str, Evidence]) -> str:
    """Everything a metadata item may legitimately be grounded in.

    The cited passages plus the source text stored beside them -- the same
    haystack a promoted detail is judged against, and never PED.md, which is not
    an Evidence object and cannot appear in this map.
    """
    return " ".join(haystack(by_label[identifier]) for identifier in cited if identifier in by_label)


def missing_numbers(values: Sequence[float], grounding: str) -> list[str]:
    """Numbers asserted by the structure that the evidence does not contain."""
    available = numeric_values(grounding)
    wanted: list[str] = []
    for value in values:
        text = str(int(value)) if float(value).is_integer() else str(value)
        if text not in available and text not in wanted:
            wanted.append(text)
    return wanted


def base(
    raw: Mapping[str, Any],
    by_label: Mapping[str, Evidence],
    *,
    field: str,
    value: Any,
) -> tuple[Grounded | None, str, dict[str, Any] | None]:
    """The two gates every metadata item passes before its own are applied.

    Returns the grounding, the text it may be checked against, and a rejection
    when either gate closed. Citing an evidence id that does not exist and
    quoting a span that is not in the evidence are the two failures that need no
    field-specific knowledge to recognise.
    """
    cited = _cited(raw, by_label)
    if not cited:
        return None, "", _rejection(
            field, value, labels(raw.get("evidence_ids"), limit=8), "no valid evidence cited"
        )
    spans = _grounded_spans(raw, cited, by_label)
    if not spans:
        return None, "", _rejection(
            field, value, cited, "no supporting span appears in the cited evidence"
        )
    # The item holding a quotation leads, so a dossier reader meets the passage
    # the claim came from before the others it was filed under.
    ordered = list(dict.fromkeys(span.evidence_id for span in spans))
    ordered += [identifier for identifier in cited if identifier not in ordered]
    return Grounded(evidence_ids=ordered, spans=spans), evidence_text(cited, by_label), None


# -- esters -------------------------------------------------------------------
def validate_ester(
    raw: Mapping[str, Any],
    by_label: Mapping[str, Evidence],
    *,
    policy: MetadataPolicy,
    parent_terms: Sequence[str] = (),
    source_count: Callable[[str], int] | None = None,
    min_sources_for_unlisted: int = 2,
) -> tuple[Ester | None, dict[str, Any] | None]:
    """Accept one proposed ester form, or say why not.

    Three things have to be true: the name normalizes to a usable id, the corpus
    actually writes that name in the evidence cited for it, and the id is either
    one this project knows or one the corpus supports from more than a single
    source.
    """
    surface = " ".join(str(raw.get("name") or raw.get("ester") or "").split())
    if not surface:
        return None, None

    identifier = normalize_ester_id(surface, parent_terms=parent_terms)
    if identifier is None:
        return None, _rejection(
            "esters", surface, _cited(raw, by_label), "not a usable ester identifier"
        )
    # An explicit variant mapping is the only way two different spellings become
    # one id. There is no fuzzy matching here by design: the distance between a
    # transcription error and a genuinely different ester is one letter either
    # way, and code cannot tell those apart.
    identifier = policy.ester_variants.get(identifier, identifier)

    grounding, grounding_text, rejection = base(
        raw, by_label, field="esters", value=surface
    )
    if rejection is not None:
        return None, rejection
    assert grounding is not None

    spellings = [surface, identifier, *strings(raw.get("aliases"), limit=6)]
    known = policy.ester_vocabulary.get(identifier)
    if known:
        spellings.append(known)
    if not any_term_in(spellings, grounding_text):
        return None, _rejection(
            "esters", surface, grounding.evidence_ids, "the ester name is not in the cited evidence"
        )

    if known is None:
        # An unfamiliar name is either a real ester this vocabulary has not met
        # or a mis-transcription. One source cannot tell those apart; two can.
        # The passage stays retrievable either way -- only the promotion to
        # canonical metadata is refused.
        support = source_count(surface) if source_count else 0
        if support < min_sources_for_unlisted:
            return None, _rejection(
                "esters",
                surface,
                grounding.evidence_ids,
                f"unrecognised ester name supported by {support} source(s); "
                f"{min_sources_for_unlisted} required before it is promoted",
            )

    compound_name = " ".join(str(raw.get("compound_name") or "").split())
    if compound_name and not term_in(compound_name, grounding_text):
        compound_name = ""

    # An alias is another spelling of THIS ester, not another ester.
    #
    # Measured on a real trenbolone run: asked for aliases, the extractor filed
    # `hexahydrobenzylcarbonate` and `hexahydrobenzocarbonate` as aliases of
    # `acetate`. Every one of them appeared in the cited evidence, so a presence
    # check passed all three and quietly merged three distinct esters into one.
    # An alias now has to normalize onto the same id, which is exact.
    aliases = [
        spelling
        for spelling in strings(raw.get("aliases"), limit=6)
        if term_in(spelling, grounding_text)
        and _same_ester(spelling, identifier, policy, parent_terms)
        and normalize(spelling) != normalize(known or display_name(surface))
    ]
    return (
        Ester(
            id=identifier,
            name=known or display_name(surface),
            compound_name=compound_name,
            aliases=aliases,
            grounding=grounding,
        ),
        None,
    )


def _same_ester(
    spelling: str, identifier: str, policy: MetadataPolicy, parent_terms: Sequence[str]
) -> bool:
    candidate = normalize_ester_id(spelling, parent_terms=parent_terms)
    return candidate is not None and policy.ester_variants.get(candidate, candidate) == identifier


def resolve_terms(proposed: str, vocabulary: Mapping[str, Sequence[str]]) -> list[str]:
    """Canonical ids for a value that may name several, spelled any known way.

    Two things a model does that a bare key lookup does not survive. It answers
    with the word the passage used -- "injectable", not the id `injection` --
    because it was told to read the passage. And it answers with more than one,
    "intramuscular/subcutaneous", because the passage said both. Neither is the
    model being unhelpful, and both used to be discarded whole.
    """
    lookup = {key.replace("_", " "): key for key in vocabulary}
    lookup.update(
        {str(spelling).casefold(): key for key, spellings in vocabulary.items()
         for spelling in spellings}
    )
    lookup.update({key: key for key in vocabulary})

    found: list[str] = []
    for part in _ROUTE_SPLIT.split(str(proposed or "")):
        cleaned = " ".join(part.split()).casefold().strip(".")
        key = lookup.get(cleaned) or lookup.get(cleaned.replace(" ", "_")) or lookup.get(
            cleaned.replace("_", " ")
        )
        if key and key not in found:
            found.append(key)
    return found


def grounded_routes(
    raw: Any,
    policy: MetadataPolicy,
    grounding_text: str,
    *,
    span_texts: Sequence[str] = (),
    compound_terms: Sequence[str] = (),
    foreign_names: Sequence[str] = (),
) -> list[str]:
    """Every route named in one value, keeping the ones the evidence supports.

    A source saying "intramuscularly or subcutaneously" named two routes, and
    reporting one of them would be reporting less than was said. Each part is
    checked against the evidence independently, so a value that is half grounded
    contributes its grounded half instead of being discarded whole.

    ``span_texts``, ``compound_terms`` and ``foreign_names`` turn on the locality
    check described in ``local_to_compound``. They are optional because the check
    needs the quoted spans rather than the whole passage, and a caller with only
    the passage is better off skipping it than running it against text it cannot
    place.
    """
    return [
        key
        for key in resolve_terms(raw, policy.routes)
        if any_term_in([key.replace("_", " "), *policy.routes[key]], grounding_text)
        and (
            not span_texts
            or local_to_compound(
                span_texts,
                [key.replace("_", " "), *policy.routes[key]],
                compound_terms=compound_terms,
                foreign_names=foreign_names,
                ester_ids=policy.ester_vocabulary,
            )[0]
        )
    ]


def attributed_ester(
    raw: Mapping[str, Any], known: Mapping[str, str] | None, policy: MetadataPolicy
) -> str:
    """The ester a dose or a PK figure is attributed to, if it is one we have.

    Restricted to esters the identity pass already accepted for this compound.
    A presence check alone is not enough: a passage can mention any number of
    chemical words, and one real run attributed a dose to `nitrate` on the
    strength of the word appearing nearby. An attribution that cannot point at an
    ester in this report's own list is dropped, and the entry keeps everything
    else it had.
    """
    proposed = normalize_ester_id(str(raw.get("ester") or ""))
    if not proposed:
        return ""
    proposed = policy.ester_variants.get(proposed, proposed)
    return proposed if proposed in (known or {}) else ""


# -- compound locality --------------------------------------------------------
# Retrieval returns passages *about* a compound. It does not return passages in
# which every sentence is about that compound, and the difference is where this
# feature's worst errors have come from: a dose of 5-HTP published as a
# trenbolone dose, and -- the one this section exists for -- a trenbolone
# report whose `injection` route rested on a span reading "injectable
# testosterone". Both claims were true of something. Neither was true of the
# compound the report is about.
#
# `attributed_substance` answers that question for a dose, because a dose says
# what it is *of*. A route or a form is written as a noun phrase instead --
# "injectable testosterone", "oral anavar", "testosterone enanthate injection"
# -- so there is no `of` to read, and the question becomes whether the clause
# naming the route names some other substance.
#
# What counts as "some other substance" is not guessed at. It is the compound
# catalog this repository already builds: 434 records with their aliases, minus
# this report's own. A clause that names a different catalog compound and not
# this one is not evidence about this one, whatever else it says.
#
# The check is deliberately quiet in three ways, because a false rejection costs
# real information and a miss costs only that this particular span goes
# unchecked. A span that names the compound passes immediately. Only the clause
# containing the term is read, so "oral tablets, unlike insulin injections"
# keeps its route. And a foreign name shorter than `_MIN_FOREIGN_CHARS` is
# ignored, because short aliases -- `test`, `eq`, `gh` -- are ordinary words as
# often as they are names.
_CLAUSE_SPLIT = re.compile(r"[,;:.!?()\[\]\"]")

# Below this a catalog name is not used for the foreign-substance check.
_MIN_FOREIGN_CHARS = 6

# Below this a word inside an alias is not distinctive enough to identify the
# compound by itself.
_MIN_NAME_CHARS = 4


# A transcript that mis-hears the compound's own name is worth recovering, and
# nothing else about a near-spelling is. `Trembolone` cost a real trenbolone
# dose: the span read "250 milligrams Trembolone per week", the name matched
# nothing, and the amount was refused as belonging to some other substance.
#
# There is no general fuzzy matching here and there must not be -- one letter
# separates a mis-transcription from a different drug, and this pipeline already
# refused to fuzzy-match ester names for that reason. What makes this case safe
# is an asymmetry that exists nowhere else: the compound the report is being
# generated for is already known, so a near-spelling *of the target* can be
# recovered while a near-spelling of anything else stays unrecognised.
#
# Three gates hold it there. The name has to be long, the edit budget is small
# and measured, and a word that is itself a catalog name is never a variant of
# anything -- `Trestolone` is two edits from `Trenbolone` and the catalog check
# is what makes that a rule rather than an arithmetic accident.
_MIN_VARIANT_CHARS = 8

# One edit, and the budget is measured rather than chosen. Across the 459
# distinct catalog words of eight characters or more there are seven pairs one
# edit apart -- `metatrutide`/`retatrutide`, `testolone`/`trestolone`,
# `sunifiram`/`unifiram` -- and thirty-nine pairs two edits apart, including
# `andarine`/`cardarine` and `aniracetam`/`piracetam`. Every one of those pairs
# is two different drugs. The catalog check below covers each of them by name,
# but the density is what matters: at two edits the neighbourhood is five times
# more crowded, so a word the catalog happens not to record is correspondingly
# more likely to be a real and different substance.
RECOVERY_EDITS = 1

# Excluding a word from the *foreign* vocabulary is the safe direction, so it
# gets the wider budget. Measured on a live trenbolone run: the corpus writes
# `Trembolone`, `Tremblone`, `Tremblon` and `tremolone`, and only the first is
# one edit away. The other three were being enrolled as foreign substances --
# the compound's own name, mis-heard, refusing the compound's own material.
#
# Getting this wrong costs a locality check that does not fire, which is the
# failure this whole check already fails towards. Getting recovery wrong
# attributes another drug's claim to this compound. The two are not symmetric
# and they do not get the same budget.
EXCLUSION_EDITS = 2

_WORD_CHARS = re.compile(r"[a-z0-9]+")


def within_edits(candidate: str, name: str, budget: int = RECOVERY_EDITS) -> bool:
    """Is the Levenshtein distance between two words within ``budget``?

    Banded, and abandoned as soon as every cell in a row exceeds the budget, so
    the cost is bounded by the budget rather than by the length of the words.
    """
    if abs(len(candidate) - len(name)) > budget:
        return False
    if candidate == name:
        return True
    previous = list(range(len(name) + 1))
    for row, left in enumerate(candidate, start=1):
        current = [row]
        for column, right in enumerate(name, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (left != right),
                )
            )
        if min(current) > budget:
            return False
        previous = current
    return previous[-1] <= budget


def _distinctive_names(compound_terms: Sequence[str], ester_ids: Mapping[str, str]) -> set[str]:
    """The words long enough to identify the compound on their own."""
    names: set[str] = set()
    for term in compound_terms:
        for word in normalize(term).split():
            if len(word) >= _MIN_VARIANT_CHARS and word not in ester_ids:
                names.add(word)
    return names


def transcription_variant(
    text: str,
    compound_terms: Sequence[str],
    *,
    ester_ids: Mapping[str, str] | None = None,
    foreign_names: Sequence[str] = (),
    budget: int = RECOVERY_EDITS,
) -> str:
    """A word in ``text`` that is a near miss of this compound's own name.

    Returns the name it was recovered as, or "" when nothing in the text is one.
    A word that the compound catalog records for some other substance is never a
    variant, however close it sits: that is a different drug spelled correctly,
    not this one spelled badly.

    ``budget`` is one edit for recovery and wider for exclusion; see
    ``RECOVERY_EDITS`` and ``EXCLUSION_EDITS`` for why those are different
    numbers and not one number used twice.
    """
    names = _distinctive_names(compound_terms, ester_ids or {})
    if not names:
        return ""
    known = {
        word
        for name in foreign_names
        for word in normalize(name).split()
        if len(word) >= _MIN_VARIANT_CHARS
    }
    for token in _WORD_CHARS.findall(normalize(text)):
        if len(token) < _MIN_VARIANT_CHARS or token in names or token in known:
            continue
        for name in names:
            if within_edits(token, name, budget):
                return name
    return ""


def names_compound(
    text: str,
    compound_terms: Sequence[str],
    ester_ids: Mapping[str, str] | None = None,
    *,
    foreign_names: Sequence[str] = (),
    recover_variants: bool = False,
) -> bool:
    """Does ``text`` refer to the compound this report is about?

    Whole aliases first, then the distinctive words inside them. The catalog
    records "Boldenone Undecylenate" as an alias and a passage writes "injectable
    boldenone"; those are the same compound, and a whole-alias comparison alone
    would say they are not.

    Ester words are skipped, because they are not distinctive. Every esterified
    compound's alias list carries one, so matching on `acetate` would read a
    passage about any acetate as a passage about this one -- which is the mistake
    this section exists to stop, made in the other direction.

    ``recover_variants`` adds the last resort: a word that is one letter away
    from this compound's own name and is not a catalog name in its own right.
    Off by default, because the caller that builds the foreign-name list asks
    this question about *other* compounds and a near-spelling there would quietly
    shrink the vocabulary the locality check runs on.
    """
    if any_term_in(list(compound_terms), text):
        return True
    esters = ester_ids or {}
    for term in compound_terms:
        for word in str(term).casefold().split():
            cleaned = word.strip("'-/(),.")
            if len(cleaned) < _MIN_NAME_CHARS or cleaned in esters:
                continue
            if term_in(cleaned, text):
                return True
    if recover_variants:
        return bool(
            transcription_variant(
                text, compound_terms, ester_ids=esters, foreign_names=foreign_names
            )
        )
    return False


def foreign_substance(
    span: str, spellings: Sequence[str], foreign_names: Sequence[str]
) -> str:
    """A different compound named in the same clause as this route or form.

    Only the clause the term appears in, and only a name from the catalog.
    Returns "" when the clause names no other compound, which is the ordinary
    case and is not a failure.
    """
    if not foreign_names:
        return ""
    # Split before normalizing: `normalize` turns a comma into a space, and the
    # comma is the boundary this check needs to see.
    for clause in _CLAUSE_SPLIT.split(str(span)):
        if not any_term_in(list(spellings), clause):
            continue
        for name in foreign_names:
            if len(name) >= _MIN_FOREIGN_CHARS and term_in(name, clause):
                return name
    return ""


# How many distinct sources have to label an entity before it is treated as a
# substance. The same rule the ester promotion gate runs on, for the same reason:
# one transcript is not enough to tell a real name from a mis-hearing.
DEFAULT_MIN_SOURCES_FOR_ENTITY = 2

# An entity longer than this many words is a phrase rather than a name. Two words
# are allowed only when the second is an ester, which is how the corpus writes
# "boldenone undecylenate".
_MAX_ENTITY_WORDS = 2


def _policy_terms(policy: MetadataPolicy) -> set[str]:
    """Every word this policy already recognises as something other than a name.

    A route, a form, a class, a marker, a unit, a PK parameter, a population word
    or a marker category is not a substance, and each of them is already written
    down. Reusing those lists is what keeps the stoplist below to the words no
    other vocabulary has a reason to carry.
    """
    known: set[str] = set()
    tables = (
        policy.routes,
        policy.forms,
        policy.drug_classes,
        policy.markers,
        policy.dose_units,
        policy.pk_parameters,
        policy.pk_units,
        policy.duration_units,
    )
    for table in tables:
        for key, spellings in table.items():
            known.add(normalize(key.replace("_", " ")))
            known.update(normalize(spelling) for spelling in spellings)
    known.update(normalize(value) for value in policy.marker_categories.values())
    known.update(normalize(term) for term in policy.human_terms)
    known.update(normalize(term) for term in policy.animal_terms)
    known.update(normalize(term) for term in policy.non_substance_entities)
    known.update(normalize(domain.replace("_", " ")) for domain in RISK_DOMAINS)
    # Risk concerns and interference wording are the largest source of entity
    # labels that are outcomes rather than names -- `gynecomastia`, `insomnia`,
    # `cross-reactivity`. They are already written down for their own fields, so
    # this list does not have to repeat them in the stoplist.
    for spec in policy.risk_domains.values():
        for concern, spellings in spec.concerns.items():
            known.add(normalize(concern.replace("_", " ")))
            known.update(normalize(spelling) for spelling in spellings)
    known.update(normalize(term) for term in policy.interference_terms)
    for direction, spellings in policy.lab_directions.items():
        known.add(normalize(direction.replace("_", " ")))
        known.update(normalize(spelling) for spelling in spellings)
    return {term for term in known if term}


def substance_entities(
    evidence: Sequence[Evidence],
    *,
    policy: MetadataPolicy,
    compound_terms: Sequence[str] = (),
    catalog_names: Sequence[str] = (),
    min_sources: int = DEFAULT_MIN_SOURCES_FOR_ENTITY,
) -> list[str]:
    """Substance names from atomic fact payloads that the catalog does not record.

    The locality vocabulary is `catalog/compounds.json`, which is the record this
    repository already builds rather than a hand-written list of words. What it
    does not contain is a research chemical, a brand the catalog spells
    differently, or an ordinary drug outside the PED domain -- and a route or a
    form stated about one of those can leak onto the report compound.

    The fix is a second vocabulary rather than a smarter matcher. Atomic facts
    already carry entity labels, they already name substances the catalog does
    not, and they are already in the index; this reads them off the evidence the
    stage retrieved anyway, so it costs no call and no pass over the store.

    Precision is what matters, because a name in this list can only ever *refuse*
    something. Five gates: the label has to look like a name rather than a
    phrase, it must not be a word one of the existing vocabularies already
    accounts for, it must not be a name of the compound being reported on, it
    must not be a near-spelling of one either, and two distinct sources have to
    have labelled a fact with it. Coverage grows as fact extraction covers more
    of the corpus, which is the reason to re-measure this after that extraction
    rather than before it.

    ``catalog_names`` is the guard on the near-spelling gate: a word the catalog
    records is a different drug spelled correctly and stays foreign.
    """
    known = _policy_terms(policy)
    esters = policy.ester_vocabulary
    sources: dict[str, set[str]] = {}
    surfaces: dict[str, str] = {}
    for item in evidence:
        for raw in item.payload.get("entities") or []:
            surface = " ".join(str(raw).split())
            key = normalize(surface)
            words = key.split()
            if len(key) < _MIN_FOREIGN_CHARS or not words:
                continue
            if len(words) > _MAX_ENTITY_WORDS:
                continue
            if len(words) == _MAX_ENTITY_WORDS and words[-1] not in esters:
                continue
            if key in known or any(word in known for word in words):
                continue
            if names_compound(surface, compound_terms, esters):
                continue
            # Measured, and it inverted the feature: a live trenbolone run
            # enrolled `Trembolone`, `Tremblone`, `Tremblon` and `tremolone` as
            # foreign substances. Those are the compound's own name mis-heard,
            # and listing them here makes the locality check refuse the
            # compound's own material -- the exact failure the transcription
            # recovery exists to fix, arriving through the other door.
            if transcription_variant(
                surface,
                compound_terms,
                ester_ids=esters,
                foreign_names=catalog_names,
                budget=EXCLUSION_EDITS,
            ):
                continue
            sources.setdefault(key, set()).add(item.source_id or item.key)
            surfaces.setdefault(key, surface)
    return sorted(
        (surfaces[key] for key, seen in sources.items() if len(seen) >= min_sources),
        key=len,
        reverse=True,
    )


def local_to_compound(
    spans: Sequence[str],
    spellings: Sequence[str],
    *,
    compound_terms: Sequence[str] = (),
    foreign_names: Sequence[str] = (),
    ester_ids: Mapping[str, str] | None = None,
) -> tuple[bool, str]:
    """Is this term's evidence about this compound? And if not, about what?

    Three outcomes per span, and only the last is a rejection: the span names
    the compound, or it names no other compound beside the term, or it names
    one. One clean span is enough for the term, because a term supported by
    three quotations is supported by any of them -- the live trenbolone run
    grounded `injection` on "use daily injections", "inject every other day"
    and "inject nandrolone decanoate", and only the third belongs to a
    different compound. Judging them as one joined string would have refused
    the other two along with it.
    """
    if not compound_terms or not foreign_names:
        return True, ""
    elsewhere = ""
    for span in spans:
        # Only a span that writes the term says anything about who the term
        # belongs to. An entry quoting "men run 100 mg per week" beside
        # "testosterone is injected intramuscularly" has one span carrying the
        # route, and it is that one the route has to answer for.
        if not any_term_in(list(spellings), span):
            continue
        if names_compound(
            span,
            compound_terms,
            ester_ids,
            foreign_names=foreign_names,
            recover_variants=True,
        ):
            return True, ""
        named = foreign_substance(span, spellings, foreign_names)
        if not named:
            return True, ""
        elsewhere = elsewhere or named
    return (False, elsewhere) if elsewhere else (True, "")


def _stated_of_compound(
    spans: Sequence[str],
    spellings: Sequence[str],
    compound_terms: Sequence[str],
    ester_ids: Mapping[str, str] | None = None,
    foreign_names: Sequence[str] = (),
) -> bool:
    """Does one span write this term *and* name this compound?

    The strict half of the locality question, and the one a definitional field
    needs. ``local_to_compound`` fails open when a span names no other compound,
    which is right for a route -- a passage about trenbolone saying "inject
    every other day" means trenbolone. It is wrong for a class: the same passage
    saying "you will want an aromatase inhibitor" names no compound either, and
    fails open onto a class the compound does not belong to.

    With no compound terms to check against there is nothing to be strict with,
    so this answers the same way the loose check does rather than refusing
    everything.
    """
    if not compound_terms:
        return True
    return any(
        names_compound(
            span,
            compound_terms,
            ester_ids,
            foreign_names=foreign_names,
            recover_variants=True,
        )
        for span in spans
        if any_term_in(list(spellings), span)
    )


# -- routes, forms and drug classes -------------------------------------------
def validate_term(
    raw: Mapping[str, Any],
    by_label: Mapping[str, Evidence],
    *,
    field: str,
    vocabulary: Mapping[str, Sequence[str]],
    compound_terms: Sequence[str] = (),
    foreign_names: Sequence[str] = (),
    ester_ids: Mapping[str, str] | None = None,
    noun: str = "",
    require_compound_named: bool = False,
) -> tuple[list[Term] | None, dict[str, Any] | None]:
    """Routes, forms or drug classes: in the vocabulary, and in the cited evidence.

    The vocabulary check is what stops a model reasoning "this is an oral
    steroid, so the route is oral". Knowing the drug class is not evidence; the
    corpus saying so is.

    ``noun`` is the singular the item's own key is named after and the word used
    in a rejection; it defaults to ``field`` without its plural ``s``, which is
    right for ``routes`` and ``forms`` and wrong for ``drug_classes``.

    ``require_compound_named`` raises the locality bar from "no other compound
    owns this" to "the span says so about *this* compound". A route is usually
    stated impersonally in a passage that is already about the compound, so
    demanding the name would throw away most of them. A class is different: it
    is a definitional statement, sources write it as one ("Trenbolone is a 19-nor
    anabolic steroid"), and the phrases are exactly the ones a passage uses for
    the *other* drugs it discusses -- "run an aromatase inhibitor alongside"
    names no compound at all and would otherwise fail open onto this one.

    Returns a list because one proposed value may legitimately name several.
    """
    noun = noun or field[:-1]
    # The item's own key first: a field called `id` next to `evidence_ids`
    # invites an evidence label, and used to receive one. Still read as a
    # fallback, since a model that answers with the older key is understood
    # rather than discarded.
    proposed = " ".join(str(raw.get(noun) or raw.get("id") or raw.get("value") or "").split())
    if not proposed:
        return None, None
    if _EVIDENCE_LABEL.fullmatch(proposed):
        return None, _rejection(
            field,
            proposed,
            _cited(raw, by_label),
            f"an evidence label was given where a {noun} name was asked for",
        )
    # One value may name several, the way "intramuscular/subcutaneous" does, and
    # may spell them any way the vocabulary knows. Each is validated separately
    # and becomes its own term; the caller flattens.
    keys = resolve_terms(proposed, vocabulary)
    if not keys:
        return None, _rejection(field, proposed, _cited(raw, by_label), "not a known term")

    grounding, grounding_text, rejection = base(raw, by_label, field=field, value=keys[0])
    if rejection is not None:
        return None, rejection
    assert grounding is not None

    supported: list[tuple[str, list[GroundedSpan]]] = []
    elsewhere = ""
    unquoted = ""
    for key in keys:
        spellings = [key.replace("_", " "), *vocabulary[key]]
        if not any_term_in(spellings, grounding_text):
            continue
        # The item's own quotation has to contain the term it asserts. Measured:
        # a `fluid_balance` concern was published quoting "Some progestins lower
        # nitric oxide ... so the vessels stiffen", which says nothing about
        # fluid. The passage did mention fluid retention elsewhere, which is why
        # the check above passed -- but a reviewer opening the dossier is shown
        # the span as the evidence for the concern, and that span was evidence
        # for something else. Same standard a dose's amount is held to.
        carrying = [span for span in grounding.spans if any_term_in(spellings, span.text)]
        if not carrying:
            unquoted = unquoted or key
            continue
        # The term is in the evidence. Whether the evidence was talking about
        # this compound when it wrote it is a separate question, and one a
        # presence check cannot ask: a trenbolone report published `injection`
        # on the strength of a span reading "injectable testosterone".
        # The term is in the evidence. Whether the evidence was talking about
        # this compound when it wrote it is a separate question, and one a
        # presence check cannot ask: a trenbolone report published `injection`
        # on the strength of a span reading "injectable testosterone".
        carried = [span.text for span in carrying]
        if require_compound_named:
            if not _stated_of_compound(
                carried, spellings, compound_terms, ester_ids, foreign_names
            ):
                elsewhere = elsewhere or "another substance"
                continue
            supported.append((key, carrying))
            continue
        local, named = local_to_compound(
            carried,
            spellings,
            compound_terms=compound_terms,
            foreign_names=foreign_names,
            ester_ids=ester_ids,
        )
        if not local:
            elsewhere = named
            continue
        supported.append((key, carrying))
    if not supported:
        if elsewhere:
            return None, _rejection(
                field,
                keys[0],
                grounding.evidence_ids,
                f"the quoted span attributes this {noun} to {elsewhere!r}, "
                "not to this compound",
            )
        if unquoted:
            return None, _rejection(
                field,
                unquoted,
                grounding.evidence_ids,
                f"the evidence mentions this {noun} but no quoted span does",
            )
        return None, _rejection(
            field, keys[0], grounding.evidence_ids, "the term is not in the cited evidence"
        )
    # Each term keeps only the spans that write it, so the dossier shows a
    # reviewer the quotation that supports *this* term rather than every
    # quotation the entry happened to carry.
    return [
        Term(
            id=key,
            grounding=Grounded(
                evidence_ids=list(
                    dict.fromkeys(
                        [span.evidence_id for span in spans] + list(grounding.evidence_ids)
                    )
                ),
                spans=list(spans),
            ),
        )
        for key, spans in supported
    ], None


# -- dosing -------------------------------------------------------------------
def _canonical_unit(raw: Any, table: Mapping[str, Sequence[str]], allowed: Sequence[str]) -> str:
    """Map a source's spelling of a unit onto the canonical one.

    "micrograms", "mcg" and "ug" are one unit. Anything the table does not cover
    stays as written and is then rejected by the vocabulary check, rather than
    being guessed at.
    """
    spelled = str(raw or "").strip()
    if not spelled:
        return ""
    folded = spelled.casefold()
    for canonical in allowed:
        if folded == canonical.casefold():
            return canonical
        for spelling in table.get(canonical, ()):
            if folded == str(spelling).casefold():
                return canonical
    return spelled


# "500 mg/week" written as a unit. Measured, and it cost every dose on a full
# trenbolone run: the extractor answered `{"unit": "mg/week"}` with no
# `frequency` on 14 of 17 entries and `{"unit": "mg/day"}` on the other 3, and
# `mg/week` is not a dose unit -- so all seventeen were refused as "no amount
# with a supported unit" and the report published `reported_dosing: []`.
#
# The entries were right. "50 to 75 milligrams intramuscularly or subcutaneously
# weekly" is an amount and a schedule, and writing the schedule into the unit is
# a formatting choice rather than a different claim. Splitting it is exact
# arithmetic on a string: `mg/week` is `mg` once a week and nothing else.
#
# It is not the same as `mg/kg`. A per-body-weight unit is a different kind of
# quantity -- it is not a dose until a body mass is chosen -- and it stays whole,
# which is why only the two `FREQUENCY_PERIODS` are read as a suffix here.
_UNIT_SCHEDULE = re.compile(
    rf"^(?P<unit>.+?)\s*/\s*(?P<period>{'|'.join(FREQUENCY_PERIODS)})s?$", re.IGNORECASE
)


def split_unit_schedule(raw: Any) -> tuple[str, Frequency | None]:
    """Separate a unit that has a schedule written into it.

    ``mg/week`` becomes ``mg`` once a week. Anything else is returned unchanged
    with no frequency, including every per-body-weight unit.

    The frequency this produces is a candidate, not a fact: it goes through the
    same wording check every other frequency does, so an entry whose evidence
    never says "weekly" loses it exactly as it would have if the extractor had
    put it in the field.
    """
    text = str(raw or "").strip()
    match = _UNIT_SCHEDULE.match(text)
    if not match:
        return text, None
    unit = match.group("unit").strip()
    if not unit or unit.casefold() in {value.casefold() for value in WEIGHT_BASED_DOSE_UNITS}:
        return text, None
    # A per-body-weight unit with a schedule on it -- `mg/kg/day` -- is already a
    # spelling of `mg/kg` in the policy table, so leaving it whole is right.
    if any(unit.casefold().endswith(f"/{basis}") for basis in ("kg", "lb")):
        return text, None
    return unit, Frequency(count=1, period=match.group("period").casefold())


def _quantity(
    raw: Any, *, table: Mapping[str, Sequence[str]], allowed: Sequence[str]
) -> Quantity | None:
    if not isinstance(raw, dict):
        return None
    return read_quantity(
        {**raw, "unit": _canonical_unit(raw.get("unit"), table, allowed)}, units=allowed
    )


def validate_dose(
    raw: Mapping[str, Any],
    by_label: Mapping[str, Evidence],
    *,
    policy: MetadataPolicy,
    known_esters: Mapping[str, str] | None = None,
    compound_terms: Sequence[str] = (),
    foreign_names: Sequence[str] = (),
    reported_text_chars: int = 240,
    min_term_overlap: float = DEFAULT_TERM_OVERLAP,
) -> tuple[DoseReport | None, dict[str, Any] | None]:
    """Accept one reported human dose, preserving exactly what the source said.

    The amount and the schedule are stored as given; the weekly figure is
    computed afterwards and marked derived. Nothing here averages, widens a
    range, or fills in a frequency the source did not state.
    """
    context = str(raw.get("context") or "").strip().casefold()
    if context not in DOSE_CONTEXTS:
        return None, _rejection(
            "reported_dosing",
            raw.get("context"),
            _cited(raw, by_label),
            f"context is not one of the {len(DOSE_CONTEXTS)} allowed values",
        )

    grounding, grounding_text, rejection = base(
        raw, by_label, field="reported_dosing", value=context
    )
    if rejection is not None:
        return None, rejection
    assert grounding is not None
    span_text = " ".join(span.text for span in grounding.spans)

    # -- amount -------------------------------------------------------------
    # Read before the population gate, because how strict that gate has to be
    # depends on what shape the dose is.
    raw_dose = raw.get("dose") if isinstance(raw.get("dose"), dict) else {}
    # A schedule written into the unit is separated before the unit is read, so
    # `{"unit": "mg/week"}` is the amount it plainly is rather than a unit this
    # schema has never heard of.
    bare_unit, implied = split_unit_schedule(raw_dose.get("unit"))
    dose = _quantity({**raw_dose, "unit": bare_unit}, table=policy.dose_units, allowed=DOSE_UNITS)
    if dose is None:
        return None, _rejection(
            "reported_dosing",
            raw.get("dose"),
            grounding.evidence_ids,
            "no amount with a supported unit",
        )
    if not any(number > 0 for number in dose.numbers):
        # "For women the tolerable dose is zero milligrams weekly" is a real
        # thing a source said and a useful thing to have written down, but it is
        # not a reported dose -- it is the absence of one. Rendering it as a dose
        # entry of 0 mg/week invites a frontend to display it beside real
        # figures as though somebody took it.
        return None, _rejection(
            "reported_dosing",
            context,
            grounding.evidence_ids,
            "a dose of zero is a statement that it is not taken, not a reported dose",
        )
    # -- the rule, rather than the arithmetic somebody did with it ----------
    # Two failures share one shape: a span that states a dose per unit of body
    # weight, and an entry that records an absolute amount.
    #
    # Measured, and the largest error this feature has produced: the span "one
    # milligram per one pound of body weight" was recorded as `1 mg` weekly. For
    # a 200-pound reader the source said 200 mg and the report said 1 -- wrong
    # by a factor of the reader's own body weight, and far worse than saying
    # nothing. Measured again on the same compound, in the other direction: "1
    # mg/lb, therefore a 225 lb person would use 225 mg" was recorded as `225
    # mg/week`. Nothing published was false, but the entry was the worked
    # example rather than the claim behind it, and a reader at 180 pounds was
    # shown a figure computed for somebody else.
    #
    # So the rule is preferred over the example, deterministically, and only
    # when the span writes the rule out. This is pattern work over verified
    # source text rather than another clause competing for a model's attention,
    # and it never derives a rule the source did not state -- dividing an
    # absolute dose by a body weight the passage happens to mention would invent
    # a per-weight figure nobody wrote. When the span states a per-weight dose
    # and no rule can be read from it unambiguously, the entry is still refused:
    # the unit is not guessed at, because guessing is choosing between `mg/lb`
    # and `mg/kg` on the speaker's behalf. And the rule has to account for the
    # amount the extractor recorded -- see `rule_explains` -- so a span carrying
    # a rule and an unrelated absolute dose beside it is refused rather than
    # rewritten into the other claim.
    rule_span = ""
    if not dose.weight_based and _PER_BODY_WEIGHT.search(with_number_words(span_text)):
        for span in grounding.spans:
            rule = body_weight_rule(span.text, policy)
            if rule is not None and rule_explains(rule, dose, span.text):
                dose, rule_span = rule, span.text
                break
        else:
            return None, _rejection(
                "reported_dosing",
                dose.unit,
                grounding.evidence_ids,
                "the quoted span states a dose per unit of body weight, but the entry "
                f"records an absolute amount in {dose.unit}",
            )

    # Checked after the substitution above, so a recovered rule answers for its
    # own unit rather than for the one the extractor wrote.
    if not any_term_in(
        [dose.unit, *policy.dose_units.get(dose.unit, ())], without_lab_units(grounding_text)
    ):
        return None, _rejection(
            "reported_dosing",
            dose.unit,
            grounding.evidence_ids,
            f"the unit {dose.unit!r} is not in the cited evidence",
        )

    # -- population ---------------------------------------------------------
    # A dose from an animal experiment must not reach this schema at all: not
    # with a caveat, not under a different context value. The evidence itself is
    # untouched and stays available to a toxicology, renal or mechanism section.
    #
    # The animal check carries this alone. There used to be a second gate
    # requiring positive evidence of a human, and it was removed because it was
    # refusing the corpus's most characteristic dosing material: a wiki cycle
    # template reading "Weeks 1-16: Equipoise, 200-250 mg, E3.5D (400-500mg per
    # week)" names no human, and nobody writes that for a horse. Measured across
    # three compounds, two of them veterinary drugs: it refused all 12 of
    # equipoise's doses, 3 of 16 on trenbolone and 6 of 17 on boldenone, and
    # every one of the nine distinct entries it cost was a human performance dose
    # -- tiered ranges, cycle protocols, "start at 5mg ED". Not one was
    # veterinary. In a corpus of performance-use material, silence about the
    # species is not evidence of a horse.
    #
    # So the rule is now: a dose is human unless something says otherwise. What
    # "says otherwise" means is graded by how close the animal wording sits and
    # by whether anything human sits close to the dose too.
    #
    #   within PROXIMITY_WINDOW of the span   always refuses
    #   anywhere in the cited evidence        refuses a per-body-weight dose,
    #                                         because `mg/kg` is how nearly
    #                                         every animal dose is written
    #   anywhere in the cited evidence        refuses an absolute dose too,
    #                                         but only when nothing NEAR the
    #                                         dose indicates a human
    #
    # The last line is the backstop that replaces the old gate, and the
    # condition on it is what keeps it honest: "animal" appears in a chunk
    # that also says "I would recommend everybody to start a little bit lower
    # at maybe 250 to 300 milligrams per week and assess your tolerance", and
    # refusing that measured, plainly human recommendation for a passing
    # mention elsewhere in the same 1,400 characters is the false rejection
    # this feature spends real information on.
    #
    # It is `near` rather than `anywhere in the cited evidence` that decides
    # the human side of that trade now. Checked against the whole passage
    # instead, one incidental "you" in an unrelated sentence -- "you can see
    # the full protocol in the appendix" -- rescued a rat study's own 40 mg
    # dose in testing, and it would rescue one this way in every transcript,
    # because second-person address is nearly universal in one and says
    # nothing about which species the number beside it belongs to. A human
    # word has to sit as close to the dose as "animal" is held to.
    #
    # `human_terms` is therefore still not a gate on its own. It only ever
    # rescues a dose that no *nearby* animal word has already refused; it can
    # never refuse one.
    near_windows = [
        window
        for window in (
            _window_around(haystack(by_label[span.evidence_id]), span.text)
            for span in grounding.spans
        )
        if window is not None
    ]
    near_text = " ".join(near_windows)
    # A span that only grounded through `span_in`'s phonetic-wobble fallback
    # has no single position in its source text to draw a window around. That
    # is rare -- most quotations are verbatim -- and the safe default when it
    # happens is the old, stricter behaviour: check the whole passage, and let
    # nothing rescue it.
    unplaced = len(near_windows) < len(grounding.spans)

    animal_near = [term for term in policy.animal_terms if term_in(term, near_text)]
    if dose.weight_based or unplaced:
        animal_far = [term for term in policy.animal_terms if term_in(term, grounding_text)]
    else:
        human_near = any_term_in(policy.human_terms, near_text)
        animal_far = (
            []
            if human_near
            else [term for term in policy.animal_terms if term_in(term, grounding_text)]
        )
    animal = animal_near or animal_far
    if animal:
        where = "supporting span" if animal_near else "cited evidence"
        return None, _rejection(
            "reported_dosing",
            context,
            grounding.evidence_ids,
            f"the {where} describes animal dosing ({', '.join(animal[:3])})",
        )

    # A schedule is grounded on its wording, not on its digits -- see
    # `frequency_terms`. An unsupported one is dropped rather than failing the
    # entry, leaving an amount with no frequency, which is a shape this schema
    # is built to carry and which produces no derived weekly figure.
    # The entry's own field first; the unit's suffix next; the quoted span last.
    # Where more than one exists they nearly always agree, and where they do not,
    # the field the schema asks for is the one the extractor meant to fill.
    frequency = read_frequency(raw.get("frequency")) or implied or frequency_from_span(span_text)
    if frequency is not None and not any_term_in(frequency_terms(frequency), grounding_text):
        frequency = None
    duration = _quantity(raw.get("duration"), table=policy.duration_units, allowed=DURATION_UNITS)

    # Checked against the quoted span, not merely somewhere in the passage.
    #
    # A 1,400-character chunk contains many numbers, and "is this figure in the
    # passage" passes almost anything. Measured: a span reading "The clinical
    # dose is 50 milligrams administered every 10 to 14 days" was published as
    # `100 mg` once a week -- the model had done the arithmetic, badly, and 100
    # appeared elsewhere in the chunk. The span is the model's own quotation of
    # the claim it is making, so that is where the claim's numbers have to be.
    absent = missing_numbers(dose.numbers, span_text)
    if absent:
        return None, _rejection(
            "reported_dosing",
            context,
            grounding.evidence_ids,
            f"numbers not in the quoted span: {', '.join(absent)}",
        )
    # Both numbers being in the span is not enough when the span states two
    # different doses. A garbled transcript reading "planning on 50 milligrams
    # three times per week it took me six weeks to get there 25 milligrams per
    # week" carries two amounts and two schedules, and the extractor paired the
    # 25 with the three-times-a-week to publish 75 mg/week -- a figure nobody
    # said, assembled from two halves of two different sentences that each
    # passed every check individually. When the span offers more amounts in this
    # unit than the entry uses, which one the frequency belongs to is not
    # something the span determines, and guessing is how a number gets invented.
    mentioned = amounts_in(span_text, dose.unit, policy.dose_units.get(dose.unit, ()))
    if not mentioned & {_as_text(number) for number in dose.numbers}:
        # The figure has to be written against the unit, not merely present.
        # "If you're 270 or 300 pounds, the same amount in your weekly dose"
        # contains 270 and 300 and the word dose, and was read as 270-300 mg --
        # but those are body weights, and nothing in that span is an amount of
        # anything. A number is a dose because a source attached a unit to it.
        return None, _rejection(
            "reported_dosing",
            context,
            grounding.evidence_ids,
            f"the quoted span states no amount in {dose.unit}",
        )
    if len(mentioned) > len(set(dose.numbers)):
        # What the span fails to determine is which amount the *schedule* belongs
        # to. The amount itself is written against the unit right here, so the
        # schedule is dropped and the amount kept -- no weekly figure is derived,
        # which is exactly the invention this guard exists to stop, and a true
        # amount survives instead of being thrown away with it. Measured on
        # liothyronine, where the corpus lists 12.5, 25, 37.5 and 50 mcg in one
        # breath: ten of fifteen dose refusals were this, on a compound whose
        # every passage enumerates its options.
        #
        # A *range* is not salvageable the same way. Two ends picked out of a
        # list of amounts is precisely the fabrication the check guards against,
        # and there is no half of it worth keeping.
        if len(set(dose.numbers)) != 1:
            return None, _rejection(
                "reported_dosing",
                context,
                grounding.evidence_ids,
                f"the quoted span states {len(mentioned)} separate amounts in {dose.unit}; "
                "a range cannot be read out of them",
            )
        frequency = None

    # A dose the span attributes to something by name has to be attributed to
    # this compound. Retrieval returns passages *about* the compound, and one of
    # them discussing trenbolone insomnia mentioned "my favorite sleep stack is
    # 100 to 200 milligrams of 5-HT" -- which was published as a trenbolone dose
    # of 700-1400 mg/week. Every other check passed: human, in-span, unit
    # present, unambiguous. It was simply a dose of a different substance.
    # Read through `names_compound` rather than by direct comparison, so a
    # transcript that mis-hears the compound's own name does not hand its dose
    # to a substance that does not exist. Measured: "250 milligrams Trembolone
    # per week" was refused because `Trembolone` matches nothing.
    named = attributed_substance(span_text, dose.unit, policy.dose_units.get(dose.unit, ()))
    if (
        named
        and compound_terms
        and not names_compound(
            named,
            compound_terms,
            policy.ester_vocabulary,
            foreign_names=foreign_names,
            recover_variants=True,
        )
    ):
        return None, _rejection(
            "reported_dosing",
            named,
            grounding.evidence_ids,
            f"the quoted span attributes this amount to {named!r}, not to this compound",
        )

    # `attributed_substance` reads "150 milligrams *of* trenbolone" and only that
    # shape. Sources write the other one just as often and it slipped through:
    # the span "750 milligrams testosterone intramuscularly weekly" was published
    # as a trenbolone dose of 750 mg/week, with no `of` for the check above to
    # find. Every other gate passed, because every other gate was satisfied -- it
    # is a real human dose, correctly quoted, of a different drug.
    #
    # So the clause carrying the amount answers the same locality question a
    # route's clause answers, through the same function: a clause that names
    # another catalog compound and not this one is not about this one. A dose
    # naming no substance at all still inherits whatever the passage is about,
    # which is the common case and stays untouched.
    unit_spellings = [dose.unit, *policy.dose_units.get(dose.unit, ())]
    local, elsewhere = local_to_compound(
        [span.text for span in grounding.spans],
        unit_spellings,
        compound_terms=compound_terms,
        foreign_names=foreign_names,
        ester_ids=policy.ester_vocabulary,
    )
    if not local:
        return None, _rejection(
            "reported_dosing",
            elsewhere,
            grounding.evidence_ids,
            f"the quoted span attributes this amount to {elsewhere!r}, not to this compound",
        )

    # The duration is a secondary attribute and routinely sits in the clause next
    # to the amount rather than inside the quoted phrase -- "participants
    # received 200 mg per week" and "for twelve weeks" are one sentence and two
    # spans. It is held to the passage rather than to the span, which is the
    # standard the amount used to be held to and is too weak only for the claim
    # itself. A duration that fails this is dropped, not the whole entry.
    if duration is not None and missing_numbers(duration.numbers, grounding_text):
        duration = None

    # -- optional structure -------------------------------------------------
    # Dropped individually rather than failing the entry: a dose reported
    # without an identifiable ester is still a dose.
    ester = attributed_ester(raw, known_esters, policy)
    routes: list[str] = []
    for value in strings(raw.get("routes") or raw.get("route"), limit=4):
        # Held to the same locality standard as a top-level route, because these
        # are promoted into that list afterwards. The dose's own attribution
        # check covers the amount and says nothing about the route beside it.
        for route in grounded_routes(
            value,
            policy,
            grounding_text,
            span_texts=[span.text for span in grounding.spans],
            compound_terms=compound_terms,
            foreign_names=foreign_names,
        ):
            if route not in routes:
                routes.append(route)

    nuance = [
        note
        for note in strings(raw.get("nuance"), limit=6)
        if _note_is_grounded(note, grounding_text, min_term_overlap)
    ]

    # The source's own wording, held to the same standard as a supporting span:
    # it is published beside the numbers, so an unverified sentence here would
    # be the one piece of this entry nothing had checked.
    reported = " ".join(str(raw.get("reported_text") or "").split())
    cited_items = [by_label[identifier] for identifier in grounding.evidence_ids]
    if not any(
        span_in(reported, item.text) or span_in(reported, merged_context(item))
        for item in cited_items
    ):
        reported = grounding.spans[0].text if grounding.spans else ""
    if rule_span:
        # The published amount is the rule now, so the wording beside it has to
        # be the wording that states the rule. Leaving the extractor's own
        # quotation would print `1 mg/lb` under a sentence about 225 pounds.
        reported = rule_span
    if len(reported) > reported_text_chars:
        reported = reported[: reported_text_chars - 1].rstrip() + "…"

    return (
        DoseReport(
            context=context,
            reported_text=reported,
            dose=dose,
            frequency=frequency,
            normalized=weekly_amount(dose, frequency),
            ester=ester,
            routes=routes,
            duration=duration,
            nuance=nuance,
            grounding=grounding,
        ),
        None,
    )


_COUNT_WORDS: dict[int, tuple[str, ...]] = {
    1: ("once",), 2: ("twice", "two times"), 3: ("three times", "thrice"),
    4: ("four times",), 5: ("five times",), 6: ("six times",), 7: ("seven times",),
    8: ("eight times",), 9: ("nine times",), 10: ("ten times",),
}


def frequency_terms(frequency: Frequency) -> list[str]:
    """The ways a source might have written this schedule.

    A frequency's numbers are an encoding, not a quotation. "300 mg per week"
    contains no digit 1, and rejecting ``{count: 1, period: week}`` because the
    passage does not say "1" would throw away almost every dose in the corpus.
    So the schedule is grounded on its wording instead, which is the check that
    actually matters: it is what stops "per week" being recorded as twice a day.
    """
    if frequency.count is not None and frequency.period:
        period = frequency.period
        adverb = "weekly" if period == "week" else "daily"
        if frequency.count == 1:
            # Both slash spellings: `normalize` keeps punctuation, so "/week" does
            # not match a source that wrote "150 mg / week" -- which is how this
            # corpus writes it often enough to have cost two grounded doses their
            # weekly figure on one equipoise run. The E-code spellings are here so
            # a schedule read out of "20mg ED" grounds on the wording the source
            # actually used; this corpus mostly writes the code.
            terms = [
                f"per {period}", f"a {period}", f"/{period}", f"/ {period}",
                f"each {period}", f"every {period}", adverb, f"once a {period}",
            ]
            terms.append("ed" if period == "day" else "e7d")
            return terms

        # A count above one has to have been *written*. The shared base spellings
        # -- "per week", "a week" -- say nothing about how many, and emitting them
        # for every count let an extractor's `{count: 3, period: week}` ground
        # itself on a span reading "150 mg per week" and publish 450 mg/week:
        # three times the figure the source states, and the exact mirror of the
        # reading bug `_counted_schedules` exists to stop. The base spellings
        # stay for count 1 alone, where "300 mg per week" really does say it.
        joins = (f"a {period}", f"per {period}", f"each {period}", adverb)
        terms = [
            f"{frequency.count}x", f"{frequency.count}x/{period}",
            f"{frequency.count}x {period}", f"{frequency.count}x per {period}",
        ]
        if period == "week" and frequency.count == 2:
            terms.append("e3.5d")
        for stem in (f"{frequency.count} times", *_COUNT_WORDS.get(frequency.count, ())):
            terms += [f"{stem} {join}" for join in joins]
        return terms
    if frequency.every is not None and frequency.unit:
        unit = frequency.unit
        terms = [
            f"every {frequency.every} {unit}s",
            f"every {frequency.every} {unit}",
            f"e{frequency.every}d" if unit == "day" else "",
        ]
        if frequency.every == 2:
            terms += [f"every other {unit}", f"every second {unit}", "eod" if unit == "day" else ""]
        return [term for term in terms if term]
    return []


# The schedules a span may state that are *not* a count on a period: the
# every-other-day family, which `Frequency` stores as an interval and which no
# amount of count parsing would reach.
#
# The counted schedules used to be enumerated here too, spelling by spelling,
# and that is precisely how this went wrong. The table held "3 times per week"
# and "three times a week" but not "three times per week" -- the spelling this
# corpus uses most, 526 times against 76 -- so it fell through to the generic
# table below, which answers *once*. "twice per day" (313), "twice per week"
# (211), "five times per week" (104), "three times weekly" and "3x/week" (35)
# all failed the same way: about 1,538 stated schedules read as once against 226
# read correctly, every error understating the weekly figure by the count.
#
# That is a false grounding, not a missed one -- "200 mg three times per week"
# published 200 mg/week behind a quotation that says 600. An enumerated
# cross-product is always missing a corner, so the count is parsed now
# (`_counted_schedules`) and only the non-count shapes remain here.
_SPECIFIC_SCHEDULES: tuple[tuple[Frequency, tuple[str, ...]], ...] = (
    (Frequency(every=2, unit="day"),
     ("every other day", "every second day", "eod", "every 2 days", "every two days")),
)

_SCHEDULE_COUNTS: dict[str, int] = {
    "once": 1, "twice": 2, "thrice": 3,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_WORD_COUNT = r"once|twice|thrice|one|two|three|four|five|six|seven|eight|nine|ten"
_COUNT_TOKEN = rf"{_WORD_COUNT}|\d{{1,2}}"

# A count written against a period. The noun between the two decides whether the
# count is a *dosing* count at all: "three times per week" is one, and "five days
# per week" is how this corpus writes a training split in 53 of the 111 places
# that spelling appears -- so `days` is matched in order to be refused, never
# read.
#
# The noun is optional so "twice a day" and "3x/week" parse, and it is a closed
# list so "200 grams per day" and "8 hours a day" do not: 73 such phrases sit in
# this corpus and not one of them is a schedule.
_COUNTED_SCHEDULE = re.compile(
    rf"\b(?P<count>{_COUNT_TOKEN})\s*"
    r"(?P<noun>x|times?|days?|doses?|injections?|shots?|pins?)?\s*"
    r"(?:(?:a|per|each)\s+(?P<period>days?|weeks?)"
    r"|/\s*(?P<slashed>days?|weeks?)"
    r"|(?P<adverb>daily|weekly))\b",
    re.IGNORECASE,
)


# A count written as a range -- "two to three times daily", 114 of them here.
# `Frequency` holds a single count, and both available answers are wrong: the
# generic table used to answer *once*, which is outside the stated range
# altogether, and taking the upper bound publishes three where the source said
# two to three. Same rule as E4.5D above: a schedule that cannot be represented
# exactly is left unread rather than rounded to whichever end flatters it.
#
# The counting noun is required of a digit range and optional of a word range,
# because that is what tells the two apart: "once or twice per day" is a range
# of counts with no noun to spare, while "20-30/day" is a range of *amounts* and
# reading it as a count would refuse a schedule the source states plainly.
_RANGE_JOIN = r"(?:to|or|-|–|—)"
_RANGE_NOUN = r"(?:x|times?|doses?|injections?|shots?|pins?)"
_COUNT_RANGE = re.compile(
    rf"\b(?:(?:{_WORD_COUNT})\s*{_RANGE_JOIN}\s*(?:{_WORD_COUNT})\s*{_RANGE_NOUN}?"
    rf"|(?:{_COUNT_TOKEN})\s*{_RANGE_JOIN}\s*(?:{_COUNT_TOKEN})\s*{_RANGE_NOUN})\s*"
    r"(?:(?:a|per|each)\s+(?:days?|weeks?)|/\s*(?:days?|weeks?)|daily|weekly)\b",
    re.IGNORECASE,
)


def _counted_schedules(span: str) -> tuple[list[Frequency], bool]:
    """Every count-on-a-period the span states, and whether one was refused.

    The second half of the answer is the point of returning a pair. A schedule
    this cannot read must not fall through to the generic table, because that
    table answers "once": "five days a week" would publish as once a week, which
    is not a figure the source stated. Refusing costs a weekly figure; guessing
    publishes a wrong one behind a real quotation.
    """
    text = str(span or "")
    ranges = [match.span() for match in _COUNT_RANGE.finditer(text)]
    found: list[Frequency] = []
    refused = bool(ranges)
    for match in _COUNTED_SCHEDULE.finditer(text):
        if any(start <= match.start() < end for start, end in ranges):
            continue
        noun = (match.group("noun") or "").casefold()
        if noun.startswith("day"):
            refused = True
            continue
        token = match.group("count").casefold()
        if not noun and token.isdigit():
            # "20-30/day" is a range of amounts taken daily, not thirty doses a
            # day. Only the word counts -- "twice a day", "twice daily" -- stand
            # without a counting noun; a bare digit against a period is an
            # amount, and leaving it to the generic tables reads it as one.
            continue
        count = int(token) if token.isdigit() else _SCHEDULE_COUNTS.get(token, 0)
        if count <= 0:
            refused = True
            continue
        adverb = (match.group("adverb") or "").casefold()
        period = match.group("period") or match.group("slashed")
        period = (period or ("day" if adverb == "daily" else "week")).casefold().rstrip("s")
        frequency = Frequency(count=count, period=period)
        if frequency not in found:
            found.append(frequency)
    return found, refused


_GENERIC_SCHEDULES: tuple[tuple[Frequency, tuple[str, ...]], ...] = (
    (Frequency(count=1, period="week"),
     ("per week", "a week", "each week", "every week", "weekly", "once a week")),
    (Frequency(count=1, period="day"),
     ("per day", "a day", "each day", "every day", "daily", "once a day")),
)

# "50-75 mg / week". The slash idiom is the commonest way this corpus writes a
# schedule and `normalize` turns the slash into a space, so matching on the bare
# period word is the only thing left -- and that would read "for one week", a
# duration, as a weekly schedule. Requiring the slash keeps the two apart.
_SLASH_PERIOD = re.compile(r"/\s*(day|week)s?\b", re.IGNORECASE)

# The dosing shorthand, which this corpus writes far more often than it writes
# the schedule out in words: ED 281 times, EOD 208, E3D 102, E3.5D 72, and a
# tail of E2D/E4D/E5D/E7D at 37. Only EOD was understood, so about 490 stated
# schedules were reaching the reader as an amount with no schedule at all.
#
# `ED` is the member that needs care, because it is also erectile dysfunction --
# a frequent enough subject here to matter. Requiring a quantity immediately
# before it separates the two cleanly: of 417 bare "ED"s in the corpus 238 sit
# against a number and 9 mean the condition, and not one of the 9 does both.
_EVERY_DAY_CODE = re.compile(r"\d\s*(?:mg|mcg|ug|g|iu)?\s*/?\s*\bED\b", re.IGNORECASE)
_EVERY_N_DAYS_CODE = re.compile(r"\bE\s?(\d+(?:\.\d+)?)\s?D\b", re.IGNORECASE)


def _code_frequency(span: str) -> Frequency | None:
    """The schedule an E-code states, when it can be represented exactly.

    ``Frequency.every`` is a whole number of days, so a fractional interval is
    only representable when it divides the week evenly -- which E3.5D does, at
    exactly twice a week. An interval that does not is left unread rather than
    rounded, because rounding E3.5D to "every 3 days" would publish a weekly
    figure 14% too high while looking just as grounded as a true one.
    """
    text = str(span or "")
    codes = {match.group(1) for match in _EVERY_N_DAYS_CODE.finditer(text)}
    if _EVERY_DAY_CODE.search(text):
        codes.add("1")
    if len(codes) != 1:
        return None
    days = float(codes.pop())
    if days <= 0:
        return None
    if days == 1:
        return Frequency(count=1, period="day")
    if days.is_integer():
        if days % 7 == 0:
            return Frequency(count=1, period="week") if days == 7 else None
        return Frequency(every=int(days), unit="day")
    if (7 / days).is_integer():
        return Frequency(count=int(7 / days), period="week")
    return None


def frequency_from_span(span: str) -> Frequency | None:
    """The schedule a span states, when it states exactly one.

    Measured on equipoise: ten grounded doses reached the frontmatter reading
    "Dosage: 50-75 mg / week" and "Beginner / intermediate: 200-600 mg/week",
    and every one of them published with no ``normalized`` figure -- the
    extractor put the schedule in neither the `frequency` field nor the unit, and
    it was sitting in the quotation the whole time.

    Read from the span rather than the passage, for the reason every other
    reading here is: the span is the model's own quotation of the claim it is
    making. A span that states two different schedules determines neither, so
    nothing is returned and the entry keeps its amount without a weekly figure.

    A counted schedule beats a generic one *on the same period*, because "twice
    a day" contains "a day" and only one of them is what the source said. On a
    different period it does not: "50 mg three times per week and 25 mg per day"
    states two schedules and determines neither, and the generic match is the
    evidence of the second one.
    """
    coded = _code_frequency(span)
    if coded is not None:
        return coded

    generic = [
        frequency for frequency, terms in _GENERIC_SCHEDULES if any_term_in(list(terms), span)
    ]
    slashed = {match.group(1).casefold() for match in _SLASH_PERIOD.finditer(str(span or ""))}
    for period in slashed:
        candidate = Frequency(count=1, period=period)
        if not any(existing.period == period for existing in generic):
            generic.append(candidate)

    stated, refused = _counted_schedules(span)
    for frequency, terms in _SPECIFIC_SCHEDULES:
        if any_term_in(list(terms), span) and frequency not in stated:
            stated.append(frequency)
    if stated or refused:
        # A period named generically that no stated schedule accounts for is a
        # second schedule, not the same one read twice.
        covered = {frequency.period or frequency.unit for frequency in stated}
        unaccounted = [one for one in generic if one.period not in covered]
        if len(stated) == 1 and not unaccounted and not refused:
            return stated[0]
        # Two schedules determine neither, and one that could not be read is not
        # an invitation to answer "once".
        return None

    if len(generic) != 1:
        return None
    return generic[0]


# "units" is how this corpus says IU for growth hormone and insulin -- "eight
# units per day", "six units of growth hormone", "one unit of growth hormone per
# day" -- and it was not a spelling of the unit at all, which cost the growth
# hormone run six grounded doses out of fourteen refusals.
#
# It is also how a lab result is written, and that sense is the larger one here:
# 339 "units per liter" against roughly 74 dosing uses. Admitting the spelling
# without excluding the denominator would let "the ALT ended up around 100 units
# per liter" ground a dose of 100 IU -- a false grounding bought with the fix for
# a missed one, which is exactly the wrong trade. So the lab phrase is removed
# before the unit is looked for, and only the dosing sense survives.
_LAB_UNITS = re.compile(
    r"\b\d+(?:\.\d+)?\s*units?\s*(?:per\s+(?:liter|litre)|/\s*l)\b", re.IGNORECASE
)


def without_lab_units(text: str) -> str:
    """``text`` with "N units per liter" removed, so U/L cannot read as a dose."""
    return _LAB_UNITS.sub(" ", str(text or ""))


# Characters of source text kept either side of a quoted span when judging
# whether a human or animal word sits close enough to be about the same dose.
# Measured against three cases, all real fixtures in `tests/test_metadata.py`:
# "your" sits 12 characters past a dose span it plainly qualifies; "animal",
# a genuine passing mention two clauses later in the same sentence, sits 68
# past one; "the animals were weighed" sits 23 past a dose that is theirs. A
# window has to clear 12 and 23 and stay under 68 -- 45 does, with margin on
# both sides.
PROXIMITY_WINDOW = 45


def _window_around(text: str, span: str, *, window: int = PROXIMITY_WINDOW) -> str | None:
    """The source text within ``window`` characters of where ``span`` sits in
    ``text``, or ``None`` when ``span`` cannot be placed in it.

    Normalised containment, the same primary match `span_in` uses -- a
    quotation that passed grounding only through its phonetic-wobble fallback
    (a reordered or mis-heard fragment) has no single position to draw a
    window around, and callers fall back to the whole text rather than guess.
    """
    normalized_text = normalize(text)
    normalized_span = normalize(span)
    index = normalized_text.find(normalized_span)
    if index < 0:
        return None
    start = max(0, index - window)
    end = min(len(normalized_text), index + len(normalized_span) + window)
    return normalized_text[start:end]


def amounts_in(span: str, unit: str, spellings: Sequence[str]) -> set[str]:
    """Every figure in ``span`` written directly against ``unit``.

    Only a number immediately followed by the unit counts, so "between 300 and
    500 mg" reads as one amount rather than two -- which is what a range looks
    like, and a range is one claim.

    Both sides go through ``with_number_words``, so "one milligram per one
    pound" is read the same as "1 mg/lb". Transcripts use both forms freely.
    """
    text = with_number_words(without_lab_units(span))
    found: set[str] = set()
    for spelling in {unit, *spellings}:
        cleaned = with_number_words(spelling)
        if not cleaned:
            continue
        # A hyphen binds the figure to the unit as tightly as a space does --
        # "a 36-unit Humatrope", "a 200-mg dose" -- and this corpus writes 134 of
        # them. Widening the gap cannot merge two figures, because the unit still
        # has to follow immediately: "20-30 mg" reads as 30 mg either way.
        for match in re.finditer(
            rf"(\d+(?:\.\d+)?)[\s-]*{re.escape(cleaned)}(?![a-z0-9])", text
        ):
            number = float(match.group(1))
            found.add(str(int(number)) if number.is_integer() else str(number))
    return found


# A figure written directly against a unit, keeping a range whole. Both ends are
# optional in the sense that "1 mg/lb" has one and "0.5 to 1 mg/kg" has two, and
# a range is one claim rather than two figures that happen to be adjacent.
_AMOUNT_RANGE = r"(\d+(?:\.\d+)?)(?:\s*(?:-|–|to|through)\s*(\d+(?:\.\d+)?))?"


def body_weight_rule(span: str, policy: MetadataPolicy) -> Quantity | None:
    """The per-body-weight rule a span states, when it states exactly one.

    A source that gives a rule and then works it out has claimed the rule:

        no more than one milligram per pound, so at 225 pounds that is 225
        milligrams a week

    ``1 mg/lb`` is what that source is asserting, and it is true for a reader of
    any weight. ``225 mg`` is an illustration of it for somebody else, and a
    reader at 180 pounds shown 225 has been given a figure computed for a body
    that is not theirs. Both are things the passage says; only one is the claim.

    The rule is *read*, never derived. Dividing a stated absolute dose by a body
    weight the passage happens to mention would produce a per-weight figure
    nobody wrote, which is the opposite of the point -- so the number and the
    per-weight unit both have to be written against each other in the span.

    ``None`` unless the reading is unambiguous. A span naming two different
    per-weight amounts, or amounts in two different per-weight units, does not
    determine which one the entry is about, and guessing is how a figure gets
    invented.
    """
    text = with_number_words(span)
    readings: dict[str, set[tuple[float, ...]]] = {}
    for unit in WEIGHT_BASED_DOSE_UNITS:
        for spelling in {unit, *policy.dose_units.get(unit, ())}:
            cleaned = with_number_words(spelling)
            if not cleaned:
                continue
            pattern = rf"{_AMOUNT_RANGE}\s*{re.escape(cleaned)}(?![a-z0-9])"
            for match in re.finditer(pattern, text):
                low = float(match.group(1))
                high = None if match.group(2) is None else float(match.group(2))
                numbers = (low,) if high is None else (min(low, high), max(low, high))
                readings.setdefault(unit, set()).add(numbers)
    if len(readings) != 1:
        return None
    ((unit, values),) = readings.items()
    if len(values) != 1:
        return None
    numbers = next(iter(values))
    raw = (
        {"value": numbers[0]}
        if len(numbers) == 1
        else {"min": numbers[0], "max": numbers[1]}
    )
    return read_quantity({**raw, "unit": unit}, units=DOSE_UNITS)


# Body weights a span states, per per-weight unit. Only the weight word that
# matches the rule's own basis counts: a rule in `mg/lb` is worked out against
# pounds, and multiplying it by a figure in kilograms would produce a number
# neither the source nor this code has any business writing down.
_WEIGHT_WORDS: dict[str, str] = {
    "kg": r"(?:kg|kgs|kilo|kilos|kilogram|kilograms)",
    "lb": r"(?:lb|lbs|pound|pounds)",
}

# How far a worked example may sit from the arithmetic and still be recognised as
# that example. Sources round -- "half a milligram per pound, so about a hundred
# milligrams at 205" is off by 2.4% and is plainly the same claim -- while an
# unrelated figure in the same span misses by an order of magnitude.
_WORKED_EXAMPLE_TOLERANCE = 0.05


def _body_weights(span: str, unit: str) -> list[float]:
    """Every body weight the span states in the rule's own weight unit."""
    word = _WEIGHT_WORDS.get(unit.rsplit("/", 1)[-1])
    if not word:
        return []
    text = with_number_words(span)
    return [float(match) for match in re.findall(rf"(\d+(?:\.\d+)?)\s*{word}\b", text)]


def rule_explains(rule: Quantity, dose: Quantity, span: str) -> bool:
    """Is ``dose`` this rule, written without its basis, or worked out from it?

    The gate that keeps rule preference from swapping one claim for another. A
    span reading "trials used 5 mg/kg but bodybuilders take 500 mg a week" states
    a rule and an unrelated absolute dose, and quietly replacing the second with
    the first would publish a figure about a different population entirely.

    Two shapes count, and nothing else does. The recorded amount is the rule's
    own number with the per-weight part dropped -- "one milligram per one pound"
    filed as `1 mg` -- or it is that number multiplied by a body weight the span
    itself states, which is what a worked example is.
    """
    recorded = sorted(dose.numbers)
    stated = sorted(rule.numbers)
    if not recorded or not stated or len(recorded) != len(stated):
        return False
    if recorded == stated:
        return True
    for weight in _body_weights(span, rule.unit):
        if all(
            abs(value - number * weight) <= _WORKED_EXAMPLE_TOLERANCE * max(value, 1.0)
            for value, number in zip(recorded, stated)
        ):
            return True
    return False


def _as_text(number: float) -> str:
    return str(int(number)) if float(number).is_integer() else str(number)


# Words that follow "of" without naming a substance. "100 mg of it" is a dose of
# whatever the passage is about; "100 mg of 5-HTP" is not.
_UNNAMED = frozenset(
    """it this that these those them the a an each any his her their my our your
    which what such same base powder oil solution suspension body weight
    bodyweight lean mass total""".split()
)


def attributed_substance(span: str, unit: str, spellings: Sequence[str]) -> str:
    """What a span says the amount is *of*, when it says so at all.

    "150 milligrams of trenbolone acetate per week" attributes its figure to a
    substance by name. "50 to 75 milligrams weekly" does not, and inherits
    whatever the passage is about. Only the first kind can be checked, and it is
    the kind that goes wrong: a passage about trenbolone-induced insomnia
    mentions "my favorite sleep stack is 100 to 200 milligrams of 5-HT", and
    that figure was published as a trenbolone dose of 700-1400 mg/week.

    Returns the attributed name, or "" when the span does not name one. Only
    ``of`` counts, never ``per`` -- "per one pound of body weight" is a basis,
    not a substance.
    """
    text = with_number_words(span)
    for spelling in sorted({unit, *spellings}, key=len, reverse=True):
        cleaned = with_number_words(spelling)
        if not cleaned:
            continue
        for match in re.finditer(
            rf"\d+(?:\.\d+)?\s*{re.escape(cleaned)}(?![a-z0-9])\s+of\s+(.{{2,40}})", text
        ):
            words = [word for word in match.group(1).split() if word]
            named = [word for word in words[:3] if word not in _UNNAMED]
            if named:
                return " ".join(named)
    return ""


def _note_is_grounded(note: str, grounding_text: str, min_term_overlap: float) -> bool:
    """A nuance line has to come from the evidence, not from around it.

    The same two backstops a promoted detail gets: every number in the note is in
    the evidence, and enough of its vocabulary is too that the sentence cannot
    have been written from general knowledge of the drug class.
    """
    if len(note) < 12:
        return False
    if numeric_values(note) - numeric_values(grounding_text):
        return False
    wanted = stemmed_terms(note)
    if not wanted:
        return False
    return len(wanted & stemmed_terms(grounding_text)) / len(wanted) >= min_term_overlap


# -- pharmacokinetics ---------------------------------------------------------
def _quantity_from_spans(
    spans: Sequence[str],
    *,
    unit: str,
    parameter_terms: Sequence[str] = (),
    unit_table: Mapping[str, Sequence[str]] | None = None,
) -> Quantity | None:
    """Read a figure out of an already-verified span.

    Only an unambiguous one. A span carrying exactly one number is a value and a
    span carrying exactly one range is a range; anything else -- two separate
    figures, or none -- is left alone, because picking between them would be
    guessing about which number the parameter refers to. "eight days" and "2-3
    days" both work, since `number_expressions` reads word-numbers and keeps a
    range whole.

    Two conditions on the span itself, and both were added after a live
    trenbolone run published figures nobody stated.

    *The span has to name the parameter.* The evidence containing the word
    "half-life" somewhere is not the same as this quotation being about one. The
    span "140 milligrams tremble acetate implants" carries exactly one number and
    was filed as a half-life of 140 days; it is a dose. This is the same standard
    a dose's amount is already held to -- the span is the model's own quotation
    of the claim it is making, so the claim has to be in it.

    *The unit comes from the span too.* "detectable over 72 hours" was recorded
    as 72 **days**, because the extractor named the unit separately and named it
    wrongly. A number and its unit are written together or the reading is a
    guess, so the unit beside the number in the span is the one that is used, and
    it has to be the unit the entry claims.
    """
    if unit not in PK_UNITS:
        return None
    spellings = [unit, *(unit_table or {}).get(unit, ())]
    for span in spans:
        if parameter_terms and not any_term_in(list(parameter_terms), span):
            continue
        expressions = number_expressions(span)
        if len(expressions) != 1:
            continue
        values = next(iter(expressions))
        numbers = [float(value) for value in values]
        # The unit has to sit against the figure in this span, not merely
        # somewhere in the passage the span came from.
        if not amounts_in(span, unit, spellings) & {_as_text(number) for number in numbers}:
            continue
        if len(numbers) == 1:
            return Quantity(unit=unit, value=numbers[0])
        if len(numbers) == 2:
            return Quantity(unit=unit, minimum=min(numbers), maximum=max(numbers))
    return None


def validate_pk(
    raw: Mapping[str, Any],
    by_label: Mapping[str, Evidence],
    *,
    policy: MetadataPolicy,
    known_esters: Mapping[str, str] | None = None,
) -> tuple[PharmacokineticValue | None, dict[str, Any] | None]:
    """Accept one PK figure, for a parameter the evidence actually named.

    The parameter is the assertion, not just a label on a number. A source
    saying "active life: 2-3 days" supports ``active_life`` and supports nothing
    about a terminal half-life, so the evidence has to contain the parameter's
    own wording before a figure can be filed under it.
    """
    parameter = str(raw.get("parameter") or "").strip().casefold().replace(" ", "_").replace("-", "_")
    if parameter not in PK_PARAMETERS:
        return None, _rejection(
            "pharmacokinetics",
            raw.get("parameter"),
            _cited(raw, by_label),
            "not a known pharmacokinetic parameter",
        )

    grounding, grounding_text, rejection = base(
        raw, by_label, field="pharmacokinetics", value=parameter
    )
    if rejection is not None:
        return None, rejection
    assert grounding is not None

    spellings = [parameter.replace("_", " "), *policy.pk_parameters.get(parameter, ())]
    if not any_term_in(spellings, grounding_text):
        return None, _rejection(
            "pharmacokinetics",
            parameter,
            grounding.evidence_ids,
            "the evidence does not name this parameter",
        )

    quantity = _quantity(raw, table=policy.pk_units, allowed=PK_UNITS)
    if quantity is None:
        # Measured: the extractor routinely gives the parameter, the unit and a
        # span reading "Active life: 2-3 days", and leaves the numbers out
        # because the span already contains them. Reading them out of the span is
        # deterministic work over verified source text, which is better done here
        # than asked for again -- and the figure is grounded by construction,
        # since the span itself has already been matched against the evidence.
        quantity = _quantity_from_spans(
            [span.text for span in grounding.spans],
            unit=_canonical_unit(raw.get("unit"), policy.pk_units, PK_UNITS),
            parameter_terms=spellings,
            unit_table=policy.pk_units,
        )
    if quantity is None:
        return None, _rejection(
            "pharmacokinetics", parameter, grounding.evidence_ids, "no value with a supported unit"
        )
    absent = missing_numbers(quantity.numbers, grounding_text)
    if absent:
        return None, _rejection(
            "pharmacokinetics",
            parameter,
            grounding.evidence_ids,
            f"numbers not present in the cited evidence: {', '.join(absent)}",
        )
    if not any_term_in([quantity.unit, *policy.pk_units.get(quantity.unit, ())], grounding_text):
        return None, _rejection(
            "pharmacokinetics",
            parameter,
            grounding.evidence_ids,
            f"the unit {quantity.unit!r} is not in the cited evidence",
        )

    return (
        PharmacokineticValue(
            parameter=parameter,
            quantity=quantity,
            ester=attributed_ester(raw, known_esters, policy),
            grounding=grounding,
        ),
        None,
    )


# -- lab interferences --------------------------------------------------------
def validate_lab_interference(
    raw: Mapping[str, Any],
    by_label: Mapping[str, Evidence],
    *,
    policy: MetadataPolicy,
) -> tuple[LabInterference | None, dict[str, Any] | None]:
    """Accept one case of a compound altering how a lab result reads.

    The narrow field, and the gate that keeps it narrow is the interference
    vocabulary. Three neighbouring things would otherwise be absorbed into this
    list, and all three are commoner in the corpus than interference itself:

    * an actual physiologic change in the marker -- the compound doing something,
      not the assay misreading it;
    * an ordinary recommendation to watch a marker, which is ``monitoring``;
    * general organ-system risk, which is ``risk_domains``.

    So the cited evidence has to contain the marker *and* wording about the
    measurement. "Trenbolone raises hematocrit" is a physiologic effect and is
    refused here however true it is; "trenbolone cross-reacts with the
    immunoassay" is what this field records.

    The direction is required wherever the source supports one and falls back to
    ``unknown_direction`` when it does not -- a passage saying a result cannot be
    trusted without saying which way it moves is still worth recording, and
    inferring the direction from the mechanism would be inventing the half the
    source withheld.
    """
    marker = str(raw.get("marker") or "").strip().casefold().replace(" ", "_").replace("-", "_")
    if marker not in policy.markers:
        return None, _rejection(
            "lab_interferences", raw.get("marker"), _cited(raw, by_label), "not a known marker"
        )

    grounding, grounding_text, rejection = base(
        raw, by_label, field="lab_interferences", value=marker
    )
    if rejection is not None:
        return None, rejection
    assert grounding is not None
    if not any_term_in([marker.replace("_", " "), *policy.markers[marker]], grounding_text):
        return None, _rejection(
            "lab_interferences",
            marker,
            grounding.evidence_ids,
            "the marker is not in the cited evidence",
        )
    if not any_term_in(policy.interference_terms, grounding_text):
        return None, _rejection(
            "lab_interferences",
            marker,
            grounding.evidence_ids,
            "the cited evidence describes no interference with a measurement, only an "
            "effect on the marker itself",
        )

    direction = (
        str(raw.get("direction") or "").strip().casefold().replace(" ", "_").replace("-", "_")
    )
    if direction not in LAB_DIRECTIONS:
        direction = ""
    if direction and direction != "unknown_direction":
        spellings = [direction.replace("_", " "), *policy.lab_directions.get(direction, ())]
        if not any_term_in(spellings, grounding_text):
            # Dropped to the honest value rather than failing the entry: the
            # interference is grounded, and only the claim about which way it
            # moves is not.
            direction = ""
    direction = direction or "unknown_direction"

    # A named assay is the most useful thing in the entry and the easiest to
    # invent, so it is held to the standard a supporting span is held to.
    assay = " ".join(str(raw.get("assay") or "").split())
    if assay:
        cited = [by_label[identifier] for identifier in grounding.evidence_ids]
        if not any(
            span_in(assay, item.text) or span_in(assay, merged_context(item)) for item in cited
        ):
            assay = ""

    return (
        LabInterference(marker=marker, direction=direction, assay=assay, grounding=grounding),
        None,
    )


# -- monitoring ---------------------------------------------------------------
_RELEVANCE = ("high", "moderate", "low")


def validate_marker(
    raw: Mapping[str, Any],
    by_label: Mapping[str, Evidence],
    *,
    policy: MetadataPolicy,
) -> tuple[list[MonitoringMarker] | None, dict[str, Any] | None]:
    """Accept the markers the sources give a reason to watch for this compound.

    Resolved through the spelling table rather than by key lookup, for the two
    reasons ``resolve_terms`` already exists for and which cost seven markers on
    a live trenbolone run. The model answers with the words the passage used --
    "c-reactive protein", "red blood cell count" -- because it was told to read
    the passage, and both of those are spellings this file already records for
    `crp` and `red_blood_cells`. And it answers with several at once,
    "AST/ALT/GGT", because the passage listed them.

    Returns a list, like ``validate_term``: one proposed value may legitimately
    name more than one marker, and each is grounded on its own wording so a list
    whose second half is unsupported keeps its first half.
    """
    proposed = " ".join(str(raw.get("marker") or "").split())
    keys = resolve_terms(proposed, policy.markers)
    if not keys:
        return None, _rejection(
            "monitoring", raw.get("marker"), _cited(raw, by_label), "not a known marker"
        )

    grounding, grounding_text, rejection = base(
        raw, by_label, field="monitoring", value=keys[0]
    )
    if rejection is not None:
        return None, rejection
    assert grounding is not None

    relevance = str(raw.get("relevance") or "").strip().casefold()
    found: list[MonitoringMarker] = []
    for marker in keys:
        if not any_term_in([marker.replace("_", " "), *policy.markers[marker]], grounding_text):
            continue
        found.append(
            MonitoringMarker(
                marker=marker,
                category=policy.marker_categories.get(marker, ""),
                relevance=relevance if relevance in _RELEVANCE else "",
                grounding=grounding,
            )
        )
    if not found:
        return None, _rejection(
            "monitoring", keys[0], grounding.evidence_ids, "the marker is not in the cited evidence"
        )
    return found, None

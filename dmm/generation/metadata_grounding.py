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
    Ester,
    Frequency,
    Grounded,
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
    """
    needle = normalize(term)
    if not needle:
        return False
    haystack_text = normalize(text)
    if not any(character.isalnum() for character in needle):
        # A symbol such as "%" has no word boundary at either end, and "50%"
        # would fail a lookbehind on its own digit.
        return needle in haystack_text
    before = r"(?<![a-z0-9])" if needle[0].isalnum() else ""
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


def _grounded_spans(
    raw: Mapping[str, Any],
    cited: Sequence[str],
    by_label: Mapping[str, Evidence],
    *,
    max_spans: int = 3,
) -> list[GroundedSpan]:
    """Verified quotations, matched the way a `key_detail`'s spans are matched."""
    found: list[GroundedSpan] = []
    for candidate in strings(raw.get("supporting_spans"), limit=6):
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


def names_compound(
    text: str, compound_terms: Sequence[str], ester_ids: Mapping[str, str] | None = None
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
        if names_compound(span, compound_terms, ester_ids):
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
        names_compound(span, compound_terms, ester_ids)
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
    span_texts = [span.text for span in grounding.spans]

    supported: list[str] = []
    elsewhere = ""
    for key in keys:
        spellings = [key.replace("_", " "), *vocabulary[key]]
        if not any_term_in(spellings, grounding_text):
            continue
        # The term is in the evidence. Whether the evidence was talking about
        # this compound when it wrote it is a separate question, and one a
        # presence check cannot ask: a trenbolone report published `injection`
        # on the strength of a span reading "injectable testosterone".
        if require_compound_named:
            if not _stated_of_compound(span_texts, spellings, compound_terms, ester_ids):
                elsewhere = elsewhere or "another substance"
                continue
            supported.append(key)
            continue
        local, named = local_to_compound(
            span_texts,
            spellings,
            compound_terms=compound_terms,
            foreign_names=foreign_names,
            ester_ids=ester_ids,
        )
        if not local:
            elsewhere = named
            continue
        supported.append(key)
    if not supported:
        if elsewhere:
            return None, _rejection(
                field,
                keys[0],
                grounding.evidence_ids,
                f"the quoted span attributes this {noun} to {elsewhere!r}, "
                "not to this compound",
            )
        return None, _rejection(
            field, keys[0], grounding.evidence_ids, "the term is not in the cited evidence"
        )
    return [Term(id=key, grounding=grounding) for key in supported], None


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
    dose = _quantity(raw_dose, table=policy.dose_units, allowed=DOSE_UNITS)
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
    if not any_term_in([dose.unit, *policy.dose_units.get(dose.unit, ())], grounding_text):
        return None, _rejection(
            "reported_dosing",
            dose.unit,
            grounding.evidence_ids,
            f"the unit {dose.unit!r} is not in the cited evidence",
        )
    if not dose.weight_based and _PER_BODY_WEIGHT.search(with_number_words(span_text)):
        # Measured, and the largest error this feature has produced: the span
        # "one milligram per one pound of body weight" was recorded as `1 mg`
        # weekly. For a 200-pound reader the source said 200 mg and the report
        # said 1 -- wrong by a factor of the reader's own body weight, and far
        # worse than saying nothing. The unit is not inferred here, because
        # inferring it would be guessing at which of `mg/lb` and `mg/kg` the
        # speaker meant; the entry is refused and the reason recorded.
        return None, _rejection(
            "reported_dosing",
            dose.unit,
            grounding.evidence_ids,
            "the quoted span states a dose per unit of body weight, but the entry "
            f"records an absolute amount in {dose.unit}",
        )

    # -- population ---------------------------------------------------------
    # A dose from an animal experiment must not reach this schema at all: not
    # with a caveat, not under a different context value. The evidence itself is
    # untouched and stays available to a toxicology, renal or mechanism section.
    #
    # Two gates, and the scope of the first widens for a per-body-weight dose.
    # `mg/kg` is how nearly every animal dose is written, and it used to be
    # refused outright on that basis -- which also threw away true human figures,
    # so the ban is gone and this carries the weight instead. For an absolute
    # dose an animal term has to appear in the quoted span; for a per-kg dose it
    # only has to appear anywhere in the cited evidence, because "5 mg/kg/day"
    # beside a paragraph about rats is not a human dose however the span reads.
    animal_scope = grounding_text if dose.weight_based else span_text
    animal = [term for term in policy.animal_terms if term_in(term, animal_scope)]
    if animal:
        where = "cited evidence" if dose.weight_based else "supporting span"
        return None, _rejection(
            "reported_dosing",
            context,
            grounding.evidence_ids,
            f"the {where} describes animal dosing ({', '.join(animal[:3])})",
        )
    if not any_term_in(policy.human_terms, grounding_text):
        return None, _rejection(
            "reported_dosing",
            context,
            grounding.evidence_ids,
            "no evidence that this dose describes humans",
        )

    # A schedule is grounded on its wording, not on its digits -- see
    # `frequency_terms`. An unsupported one is dropped rather than failing the
    # entry, leaving an amount with no frequency, which is a shape this schema
    # is built to carry and which produces no derived weekly figure.
    frequency = read_frequency(raw.get("frequency"))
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
        return None, _rejection(
            "reported_dosing",
            context,
            grounding.evidence_ids,
            f"the quoted span states {len(mentioned)} separate amounts in {dose.unit}; "
            "which the frequency belongs to is ambiguous",
        )

    # A dose the span attributes to something by name has to be attributed to
    # this compound. Retrieval returns passages *about* the compound, and one of
    # them discussing trenbolone insomnia mentioned "my favorite sleep stack is
    # 100 to 200 milligrams of 5-HT" -- which was published as a trenbolone dose
    # of 700-1400 mg/week. Every other check passed: human, in-span, unit
    # present, unambiguous. It was simply a dose of a different substance.
    named = attributed_substance(span_text, dose.unit, policy.dose_units.get(dose.unit, ()))
    if named and compound_terms and not any_term_in(list(compound_terms), named):
        return None, _rejection(
            "reported_dosing",
            named,
            grounding.evidence_ids,
            f"the quoted span attributes this amount to {named!r}, not to this compound",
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


_COUNT_WORDS = {1: ("once",), 2: ("twice", "two times"), 3: ("three times", "thrice")}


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
        terms = [f"per {period}", f"a {period}", f"/{period}", f"each {period}", f"every {period}"]
        if frequency.count == 1:
            terms += [f"{period}ly" if period == "week" else "daily", f"once a {period}"]
        else:
            terms += [
                f"{frequency.count} times a {period}",
                f"{frequency.count} times per {period}",
                f"{frequency.count}x",
                *[f"{word} a {period}" for word in _COUNT_WORDS.get(frequency.count, ())],
                *[f"{word} {period}ly" for word in _COUNT_WORDS.get(frequency.count, ())],
            ]
        return terms
    if frequency.every is not None and frequency.unit:
        unit = frequency.unit
        terms = [f"every {frequency.every} {unit}s", f"every {frequency.every} {unit}"]
        if frequency.every == 2:
            terms += [f"every other {unit}", f"every second {unit}", "eod" if unit == "day" else ""]
        return [term for term in terms if term]
    return []


def amounts_in(span: str, unit: str, spellings: Sequence[str]) -> set[str]:
    """Every figure in ``span`` written directly against ``unit``.

    Only a number immediately followed by the unit counts, so "between 300 and
    500 mg" reads as one amount rather than two -- which is what a range looks
    like, and a range is one claim.

    Both sides go through ``with_number_words``, so "one milligram per one
    pound" is read the same as "1 mg/lb". Transcripts use both forms freely.
    """
    text = with_number_words(span)
    found: set[str] = set()
    for spelling in {unit, *spellings}:
        cleaned = with_number_words(spelling)
        if not cleaned:
            continue
        for match in re.finditer(
            rf"(\d+(?:\.\d+)?)\s*{re.escape(cleaned)}(?![a-z0-9])", text
        ):
            number = float(match.group(1))
            found.add(str(int(number)) if number.is_integer() else str(number))
    return found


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
def _quantity_from_spans(spans: Sequence[str], *, unit: str) -> Quantity | None:
    """Read a figure out of an already-verified span.

    Only an unambiguous one. A span carrying exactly one number is a value and a
    span carrying exactly one range is a range; anything else -- two separate
    figures, or none -- is left alone, because picking between them would be
    guessing about which number the parameter refers to. "eight days" and "2-3
    days" both work, since `number_expressions` reads word-numbers and keeps a
    range whole.
    """
    if unit not in PK_UNITS:
        return None
    for span in spans:
        expressions = number_expressions(span)
        if len(expressions) != 1:
            continue
        values = next(iter(expressions))
        numbers = [float(value) for value in values]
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


# -- monitoring ---------------------------------------------------------------
_RELEVANCE = ("high", "moderate", "low")


def validate_marker(
    raw: Mapping[str, Any],
    by_label: Mapping[str, Evidence],
    *,
    policy: MetadataPolicy,
) -> tuple[MonitoringMarker | None, dict[str, Any] | None]:
    """Accept one marker the sources give a reason to watch for this compound."""
    marker = str(raw.get("marker") or "").strip().casefold().replace(" ", "_").replace("-", "_")
    if marker not in policy.markers:
        return None, _rejection(
            "monitoring", raw.get("marker"), _cited(raw, by_label), "not a known marker"
        )

    grounding, grounding_text, rejection = base(
        raw, by_label, field="monitoring", value=marker
    )
    if rejection is not None:
        return None, rejection
    assert grounding is not None
    if not any_term_in([marker.replace("_", " "), *policy.markers[marker]], grounding_text):
        return None, _rejection(
            "monitoring", marker, grounding.evidence_ids, "the marker is not in the cited evidence"
        )

    relevance = str(raw.get("relevance") or "").strip().casefold()
    return (
        MonitoringMarker(
            marker=marker,
            category=policy.marker_categories.get(marker, ""),
            relevance=relevance if relevance in _RELEVANCE else "",
            grounding=grounding,
        ),
        None,
    )

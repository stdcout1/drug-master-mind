"""Structured report metadata: the types, the vocabularies, and the arithmetic.

The report's frontmatter is the contract a frontend and a backend parse. Prose
answers "what does this compound do"; this answers "which esters exist", "what
did each source report as a dose", "what did it say the active life was", and it
answers them without anybody having to read the paragraphs.

Three rules run through every type here.

*Reported and derived stay apart.* A source that says "50 mg every other day"
said exactly that. ``175 mg/week`` is arithmetic this module performs, and it is
emitted under its own key with ``derived: true`` so a reader is never shown a
number and told a source wrote it. The model extracts amount, unit and
frequency; it is never asked to multiply, because multiplication is something
ordinary code does correctly every time.

*Empty means empty.* ``esters: []`` is the right answer for metformin, for a
peptide, and for an oral tablet. There is no ``none``, no ``n/a``, and no
``oral`` standing in for an ester the compound does not have. Inside an object a
field the source did not support is omitted rather than nulled, which is the same
rule ``Evidence.provenance()`` already follows for per-source-type keys.

*The vocabularies are closed where the meaning is a contract.* ``DOSE_CONTEXTS``
is eight values and no more: a consumer switching on it must not one day meet a
ninth. Notably absent, and deliberately so, is any veterinary or animal value —
animal literature is legitimate evidence for mechanism and toxicology and stays
fully retrievable, but a dose given to rats is not a reported human dose and
there is no representation here for it to become one.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from dmm.generation.grounding import GroundedSpan

# The eight contexts a reported human dose may carry. Closed on purpose: this is
# the value a frontend groups and labels by, and a ninth arriving unannounced
# would silently fall through every consumer's switch.
#
# There is no veterinary, animal_study or animal_experiment member. That is the
# animal-dosing rule expressed as a type rather than as a prompt instruction --
# `5 mg/kg/day in rats` has nowhere to go in this schema even if an extractor
# tries to put it somewhere.
DOSE_CONTEXTS: tuple[str, ...] = (
    "approved_human",
    "off_label_human",
    "clinical_trial",
    "case_report",
    "observational",
    "performance_use_report",
    "community_report",
    "author_opinion",
)

# Contexts whose meaning is inherently a human one. Used as one half of the
# human-applicability gate; it is a necessary condition, never a sufficient one.
HUMAN_DOSE_CONTEXTS: frozenset[str] = frozenset(DOSE_CONTEXTS)

# Absolute amount units. Deliberately not exhaustive of chemistry: a compound
# dosed in IU is as first-class as one dosed in mg, and anything not covered here
# or below is rejected with a reason rather than coerced into mg.
ABSOLUTE_DOSE_UNITS: tuple[str, ...] = ("mcg", "mg", "g", "IU")

# Per-body-weight units. A real and common way for a source to state a dose, and
# refusing to represent them threw away true information: clinical trial doses
# are routinely per kilogram, and the corpus states performance-use rules the
# same way ("no more than one milligram per pound of body weight"). Reporting
# "the source did not say" when the source did say is its own kind of dishonesty.
#
# Supporting the unit is not the same as capturing every such dose. Two other
# gates still apply and both are deliberate: a passage that is veterinary is
# refused by the animal gate whatever its unit, and a figure written as a
# fraction in words ("half a milligram") is refused because `numeric_values`
# does not read "half" as a number -- and must not learn to, since this corpus
# says "half-life" on nearly every page.
#
# They are kept separate from the absolute units because they do not mean the
# same thing and must never be added together. `5 mg/kg` is not a dose until a
# body mass is chosen, and choosing one here would be the pipeline inventing the
# reader. `Quantity.basis` says which kind an entry is, so a consumer can tell
# without parsing the unit string.
#
# `lb` is not converted to `kg`, for the same reason `mcg` is not converted to
# `mg`: the figure a source wrote is the figure this reports.
WEIGHT_BASED_DOSE_UNITS: tuple[str, ...] = (
    "mcg/kg", "mg/kg", "g/kg", "IU/kg", "mcg/lb", "mg/lb", "g/lb", "IU/lb",
)

# Volume units. A compound the corpus doses by volume could not be recorded at
# all before schema 6: the omega-3 run refused `1 tbsp`, `5 mL` (twice) and
# `10 mL` with "no amount with a supported unit", and liquid is the ordinary
# form for fish oil, MCT oil, liquid carnitine and the research presentations of
# clenbuterol and T3.
#
# A volume is not a mass and there is no conversion between them, because the
# concentration that would license one is a separate fact that is usually not in
# the same passage -- the reasoning that removed `reported_concentrations` in
# v4->v5. So these are kept out of `ABSOLUTE_DOSE_UNITS` and never reconciled
# against a figure in mg, and `weekly_amount` declines to derive a weekly volume
# (see `metadata_grounding.weekly_amount`): `normalized` is the block FORMAT.md
# tells a consumer is safe to sum, and a volume in it would not be.
#
# `mL` carries a hazard `tbsp` does not, and it is handled in grounding rather
# than here: the corpus writes 618 `N ml` spans of which 62 name a vial, amp or
# bottle -- a container, not a dose -- and 127 more are `N mg/ml`
# concentrations. `without_container_volumes` strips those before an amount is
# looked for, the same shape as `without_lab_units` for `units`.
VOLUME_DOSE_UNITS: tuple[str, ...] = ("mL", "tbsp")

DOSE_UNITS: tuple[str, ...] = ABSOLUTE_DOSE_UNITS + WEIGHT_BASED_DOSE_UNITS + VOLUME_DOSE_UNITS

# What an amount is measured against. Absent on an absolute dose; a consumer that
# sees `body_weight` knows it needs a body mass before the number means a dose,
# and knows not to compare it with an absolute one.
BASIS_BODY_WEIGHT = "body_weight"

# How often an amount is taken. Only these two normalize to a weekly figure;
# anything else leaves `normalized` off the entry entirely.
FREQUENCY_PERIODS: tuple[str, ...] = ("day", "week")

DURATION_UNITS: tuple[str, ...] = ("day", "week", "month")

# Pharmacokinetic parameters, kept distinct. A source reporting "active life:
# 2-3 days" and one reporting "terminal half-life: 8 days" are not two estimates
# of one quantity, and collapsing both into `half_life` would invent a
# disagreement between them -- or worse, resolve one that is real.
PK_PARAMETERS: tuple[str, ...] = (
    "half_life",
    "terminal_half_life",
    "active_life",
    "release_duration",
    "duration_of_action",
    "time_to_peak",
    "clearance",
    "bioavailability",
)

# `minute` is here for the peptides. A growth hormone half-life is twenty to
# thirty minutes and a Selank half-life is two, and with the smallest unit at
# an hour every one of them was unpublishable -- 28 half-lives are stated in
# minutes in this corpus, and the catalog carries 87 peptides.
PK_UNITS: tuple[str, ...] = (
    "minute", "hour", "day", "week", "month", "percent", "L/h", "mL/min",
)

# The broad systems a compound may carry risk in. Closed, and closed at the level
# of a *system* rather than a marker: LDL, HDL, glucose, HbA1c, hematocrit, ALT
# and AST are markers, and a marker belongs under `monitoring` or as a concern
# beneath a domain -- never as a top-level domain. The two that were previously
# here at marker granularity, `lipids` and `glucose_metabolism`, fold into
# `metabolic`, which is what they are. `marker_categories` in
# config/metadata_objectives.yaml is a different vocabulary and keeps both; see
# FORMAT.md 6.7.
#
# Sixteen values, and the extraction that fills them explores every one of them
# for every compound. That is the point of the field: a list assembled from
# whatever the retrieved passages happened to mention is not systematic coverage,
# and cannot be read as any.
RISK_DOMAINS: tuple[str, ...] = (
    "cardiovascular",
    "hematologic",
    "hepatic",
    "renal",
    "metabolic",
    "endocrine",
    "reproductive",
    "neurologic",
    "psychiatric",
    "sleep",
    "respiratory",
    "dermatologic",
    "musculoskeletal",
    "gastrointestinal",
    "injection_related",
    "other",
)

# Top-level frontmatter keys this feature owns, in render order. Every one is
# always present and every one has an extractor behind it.
#
# Two keys left in schema 5. `reported_concentrations` and `source_disagreements`
# were declared in v4 and never filled, and a permanent empty placeholder is
# worse than an absent key: it promises a consumer a value nothing is going to
# supply. Neither had an extractor, a grounding rule or a vocabulary, and
# `reported_concentrations` never resolved its one open question -- an
# underground-lab concentration is not a dose report, so its `context` is not one
# of the eight `DOSE_CONTEXTS` and it would have needed a second small vocabulary
# of its own before a line of it could be written. They were removed rather than
# implemented.
#
# One key left in schema 6, and for the opposite reason: `lab_interferences` had
# a full extractor, a grounding rule and two vocabularies, and still did not earn
# its own retrieval objective and model call. It fired on two of the ten schema-5
# reports on disk -- trenbolone and equipoise, both `{marker: estradiol,
# direction: unknown_direction}` -- and `unknown_direction` is the one member of
# its direction vocabulary that carries no information. It was not a grounding
# failure that tuning could recover: the pass returned `[]` on masteron,
# omega-3, clomiphene and metformin, so the model proposed nothing and grounding
# never got the chance to refuse anything. The corpus does not discuss assay
# interference, which is a reasonable thing for lifter transcripts and a wiki not
# to discuss.
#
# The fact itself was not dropped. It moved to `endocrine.assay_interference` in
# `config/metadata_objectives.yaml`, where it costs nothing: a risk-domain pass
# is one model call however many queries feed its window.
METADATA_FIELDS: tuple[str, ...] = (
    "routes",
    "forms",
    "primary_formulation",
    "esters",
    "reported_dosing",
    "pharmacokinetics",
    "monitoring",
    "risk_domains",
)

# Fields declared in the contract with no extractor behind them. Empty, and kept
# as a name rather than deleted: it is the constant `frontmatter()` and
# `FORMAT.md` are written against, and the next field to be declared ahead of its
# extractor belongs here rather than in a comment.
UNPOPULATED_FIELDS: tuple[str, ...] = ()

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_ESTER_ID = re.compile(r"^[a-z][a-z0-9]{2,63}$")


def _plain(text: str) -> str:
    """Casefold and drop accents, keeping letters and digits only."""
    decomposed = unicodedata.normalize("NFKD", str(text))
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _NON_ALNUM.sub("", stripped.casefold())


def _number(value: Any) -> float | None:
    """A finite number, or ``None``. Bools are not numbers."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def strings(values: Any, limit: int = 12) -> list[str]:
    """Whitespace-collapsed, deduplicated strings from a model-supplied list."""
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, Iterable) or isinstance(values, (dict, bytes)):
        return []
    out: list[str] = []
    for value in values:
        text = " ".join(str(value).split())
        if text and text not in out:
            out.append(text)
        if len(out) >= limit:
            break
    return out


def _tidy(number: float) -> float | int:
    """Render 175.0 as 175 and 3.5 as 3.5, so the YAML reads like a figure."""
    rounded = round(number, 3)
    return int(rounded) if float(rounded).is_integer() else rounded


def normalize_ester_id(surface: str, *, parent_terms: Sequence[str] = ()) -> str | None:
    """A stable identifier for an ester name as the corpus happened to spell it.

    Case, spacing, hyphens and accents are the only differences collapsed, plus a
    leading parent-compound word: ``Boldenone undecylenate``,
    ``boldenone-undecylenate`` and ``Undecylenate`` are one ester, and
    ``hexahydrobenzyl carbonate`` is the same ester as
    ``Hexahydrobenzylcarbonate``.

    Nothing fuzzier than that. There is no edit distance and no stemming here on
    purpose: ``propionate`` and ``proprionate`` differing by a letter is a
    transcription wobble, but so is the difference between two real esters, and
    code cannot tell those apart. Two spellings become one id only when they
    normalize to the same string or when the variant table in
    ``config/metadata_objectives.yaml`` says so explicitly.
    """
    words = [word for word in re.split(r"[\s ]+", str(surface).strip()) if word]
    if not words:
        return None
    parents = {_plain(term) for term in parent_terms if str(term).strip()}
    # "Boldenone undecylenate" names the ester of a parent; the parent is not
    # part of the ester's identity. Only ever strips a leading word, and never
    # the last one, so a bare "Undecylenate" survives even when the compound is
    # itself called that.
    while len(words) > 1 and _plain(words[0]) in parents:
        words = words[1:]
    if len(words) > 1 and _plain(words[-1]) == "ester":
        words = words[:-1]
    identifier = _plain(" ".join(words))
    return identifier if _ESTER_ID.match(identifier) else None


def display_name(surface: str) -> str:
    """The ester's name as a reader should see it, from how a source wrote it."""
    text = " ".join(str(surface).split())
    return text[:1].upper() + text[1:] if text else ""


@dataclass
class Quantity:
    """One value, or a range, with the unit the source used.

    Both shapes exist because both occur and they do not mean the same thing.
    "500 mg" is a value; "300-500 mg" is a range, and rewriting it as 400 would
    invent a precision the source refused to give.
    """

    unit: str
    value: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    # "body_weight" when the amount is per kilogram or per pound, empty when it
    # is an absolute amount. Carried explicitly rather than left to be inferred
    # from the unit string, because the difference decides whether two figures
    # can be compared at all.
    basis: str = ""

    @property
    def numbers(self) -> list[float]:
        return [n for n in (self.value, self.minimum, self.maximum) if n is not None]

    @property
    def weight_based(self) -> bool:
        return self.basis == BASIS_BODY_WEIGHT

    def as_dict(self, *, unit_key: str = "unit") -> dict[str, Any]:
        record: dict[str, Any] = {}
        if self.value is not None:
            record["value"] = _tidy(self.value)
        if self.minimum is not None:
            record["min"] = _tidy(self.minimum)
        if self.maximum is not None:
            record["max"] = _tidy(self.maximum)
        if self.unit:
            record[unit_key] = self.unit
        if self.basis:
            record["basis"] = self.basis
        return record

    def scaled(self, factor: float, unit: str) -> "Quantity":
        return Quantity(
            unit=unit,
            value=None if self.value is None else self.value * factor,
            minimum=None if self.minimum is None else self.minimum * factor,
            maximum=None if self.maximum is None else self.maximum * factor,
            basis=self.basis,
        )


def read_quantity(
    raw: Any, *, units: Sequence[str], unit_key: str = "unit"
) -> Quantity | None:
    """Parse a model-supplied ``{value|min,max, unit}`` object.

    Returns ``None`` rather than a partial object: a quantity with no number, or
    with a unit outside the allowed vocabulary, is not something this schema can
    represent, and the caller records why.
    """
    if not isinstance(raw, dict):
        return None
    allowed = {unit.casefold(): unit for unit in units}
    unit = allowed.get(str(raw.get(unit_key) or raw.get("unit") or "").strip().casefold())
    if unit is None:
        return None
    value = _number(raw.get("value"))
    minimum = _number(raw.get("min"))
    maximum = _number(raw.get("max"))
    if minimum is not None and maximum is not None and minimum > maximum:
        minimum, maximum = maximum, minimum
    if value is None and minimum is None and maximum is None:
        return None
    # A "range" with only one end is a value written the long way round.
    if value is None and (minimum is None) != (maximum is None):
        value, minimum, maximum = (minimum if minimum is not None else maximum), None, None
    # ...and one end beside a value is the other end of a range. Models emit
    # `{"value": 40, "max": 60}` for "started at 40 micrograms, increased to
    # 60", and that published as `{value: 40, max: 60}` -- two shapes at once,
    # which FORMAT.md says never happens, and which left a consumer reading
    # `value` seeing 40 where the source described 40 to 60. `{"value": 120,
    # "max": 80}` was worse: a value above its own maximum. Folding the loose
    # value into the empty end makes it one range, and the swap below then puts
    # the ends in order.
    if value is not None and (minimum is None) != (maximum is None):
        if minimum is None:
            minimum, value = value, None
        else:
            maximum, value = value, None
        if minimum > maximum:
            minimum, maximum = maximum, minimum
    # A range is one claim, and a point value beside it is not a second one --
    # models emit `{"value": 75, "min": 75, "max": 350}` and a consumer reading
    # `value` would then see 75 where the source said 75 to 350. The range wins.
    if minimum is not None and maximum is not None:
        value = None
        # ...and a range whose ends are equal is a single figure written the
        # long way round. `min: 1, max: 1` reads as a range that is not one.
        if minimum == maximum:
            value, minimum, maximum = minimum, None, None
    return Quantity(
        unit=unit,
        value=value,
        minimum=minimum,
        maximum=maximum,
        basis=BASIS_BODY_WEIGHT if unit in WEIGHT_BASED_DOSE_UNITS else "",
    )


@dataclass
class Frequency:
    """How often an amount is taken, kept separate from how much.

    Two shapes, because sources use both: ``twice a day`` is ``count 2 / period
    day``, and ``every other day`` is ``every 2 / unit day``. A source that gave
    an amount and no schedule produces no ``Frequency`` at all — inventing one is
    how "500 mg" quietly becomes "500 mg per week".
    """

    count: int | None = None
    period: str = ""
    every: int | None = None
    unit: str = ""

    def as_dict(self) -> dict[str, Any]:
        if self.count is not None and self.period:
            return {"count": self.count, "period": self.period}
        if self.every is not None and self.unit:
            return {"every": self.every, "unit": self.unit}
        return {}

    @property
    def numbers(self) -> list[float]:
        return [float(n) for n in (self.count, self.every) if n is not None]


def read_frequency(raw: Any) -> Frequency | None:
    if not isinstance(raw, dict):
        return None
    periods = {period.casefold(): period for period in FREQUENCY_PERIODS}
    count = _number(raw.get("count"))
    period = periods.get(str(raw.get("period") or "").strip().casefold(), "")
    every = _number(raw.get("every"))
    unit = periods.get(str(raw.get("unit") or "").strip().casefold(), "")
    if count is not None and count > 0 and period:
        return Frequency(count=int(count), period=period)
    if every is not None and every > 0 and unit:
        return Frequency(every=int(every), unit=unit)
    return None


def weekly_multiplier(frequency: Frequency | None) -> float | None:
    """Administrations per week, or ``None`` when that cannot be known.

    ``None`` is a real answer and the common one. It is what "500 mg per
    administration, frequency unstated" deserves, and returning a number there
    would be the pipeline making one up.
    """
    if frequency is None:
        return None
    if frequency.count is not None and frequency.period:
        per_week = {"day": 7.0, "week": 1.0}.get(frequency.period)
        return None if per_week is None else frequency.count * per_week
    if frequency.every is not None and frequency.every > 0 and frequency.unit:
        per_week = {"day": 7.0, "week": 1.0}.get(frequency.unit)
        return None if per_week is None else per_week / frequency.every
    return None


def weekly_amount(dose: Quantity | None, frequency: Frequency | None) -> Quantity | None:
    """The weekly total, computed here rather than asked of a model.

    ``50 mg every other day`` is 3.5 administrations a week and so 175 mg/week;
    ``20 mg/day`` is 140 mg/week. Ranges scale at both ends and stay a range.

    The unit's scale is never converted. ``100 mcg/day`` becomes ``700
    mcg/week``, not ``0.7 mg/week``: a compound dosed in micrograms is discussed
    in micrograms, and rewriting the unit to look tidier moves the figure further
    from what anybody actually said.

    A per-body-weight dose normalizes the same way and stays per-body-weight:
    ``5 mg/kg/day`` becomes ``35 mg/kg/week``, carrying its ``basis`` forward.
    That much is arithmetic the frequency supports. What is never done is
    resolving the weight — turning ``5 mg/kg`` into ``400 mg`` needs a body mass,
    and the only place one could come from is an assumption about the reader.

    A volumetric dose gets no weekly figure at all, which is the one place this
    function declines arithmetic it could perform. ``5 mL twice a day`` really is
    70 mL a week, but ``normalized`` is the block ``FORMAT.md`` tells a consumer
    is safe to sum and compare, and a volume is only comparable with another
    volume of the same preparation. Two fish-oil products at 5 mL are not the
    same dose, and nothing in the record says so. The reported amount stands on
    its own and the reader converts, or does not.
    """
    if dose is None or not dose.unit:
        return None
    if dose.unit in VOLUME_DOSE_UNITS:
        return None
    factor = weekly_multiplier(frequency)
    if factor is None:
        return None
    return dose.scaled(factor, f"{dose.unit}/week")


@dataclass
class Grounded:
    """Provenance shared by every metadata item.

    ``evidence_ids`` are labels in the metadata evidence set, the same ``E<n>``
    convention each report section already uses within its own scope. ``spans``
    are the verified quotations behind the item; they go to the dossier and the
    debug artifacts, not into the frontmatter, which carries the references only.
    """

    evidence_ids: list[str] = field(default_factory=list)
    spans: list[GroundedSpan] = field(default_factory=list)

    def refs(self) -> dict[str, Any]:
        return {"evidence_refs": list(self.evidence_ids)} if self.evidence_ids else {}

    def provenance(self) -> dict[str, Any]:
        return {
            "evidence_ids": list(self.evidence_ids),
            "supporting_spans": [span.as_dict() for span in self.spans],
        }


@dataclass
class Term:
    """A single vocabulary term with the evidence behind it.

    ``routes`` and ``forms`` render as plain strings, because that is what a
    consumer wants to switch on, but they are grounded like everything else. The
    provenance lives here and reaches the dossier; only the id reaches the
    frontmatter.
    """

    id: str
    grounding: Grounded = field(default_factory=Grounded)

    def as_dossier(self) -> dict[str, Any]:
        return {"id": self.id, **self.grounding.provenance()}

    def identity(self) -> tuple:
        return (self.id,)


@dataclass
class Ester:
    """One ester form of the parent compound that the corpus supports.

    Note "of the parent compound", not "of the report's title". A report called
    Equipoise is mostly about boldenone undecylenate, but if the corpus also
    documents boldenone acetate then boldenone acetate belongs here. Which one
    the page is chiefly about is a different question, answered by
    ``primary_formulation`` when the evidence separates them.
    """

    id: str
    name: str
    compound_name: str = ""
    aliases: list[str] = field(default_factory=list)
    grounding: Grounded = field(default_factory=Grounded)

    def as_frontmatter(self) -> dict[str, Any]:
        record: dict[str, Any] = {"id": self.id, "name": self.name}
        if self.compound_name:
            record["compound_name"] = self.compound_name
        record["aliases"] = list(self.aliases)
        record.update(self.grounding.refs())
        return record

    def as_dossier(self) -> dict[str, Any]:
        return {**self.as_frontmatter(), **self.grounding.provenance()}


@dataclass
class DoseReport:
    """One source's account of a human dose, kept as that source gave it.

    Separate reports stay separate. Three sources saying 200-300, 300-500 and
    500 mg/week are three entries, not one 200-500 range and certainly not a
    350 mg/week average -- both of those describe a consensus nobody stated.
    """

    context: str
    reported_text: str = ""
    dose: Quantity | None = None
    frequency: Frequency | None = None
    normalized: Quantity | None = None
    ester: str = ""
    # A list, not one route, because sources name more than one and picking
    # between them loses what was said. "50 to 75 milligrams intramuscularly or
    # subcutaneously weekly" names two, and a singular field forced that entry to
    # carry one of them or neither -- it carried neither. Always a list, so a
    # consumer reads it one way whether the source named one route or three.
    routes: list[str] = field(default_factory=list)
    duration: Quantity | None = None
    nuance: list[str] = field(default_factory=list)
    grounding: Grounded = field(default_factory=Grounded)

    def as_frontmatter(self) -> dict[str, Any]:
        record: dict[str, Any] = {"context": self.context}
        if self.reported_text:
            record["reported_text"] = self.reported_text
        if self.dose is not None:
            record["dose"] = self.dose.as_dict()
        if self.frequency is not None and self.frequency.as_dict():
            record["frequency"] = self.frequency.as_dict()
        if self.normalized is not None:
            # `derived` says out loud that this number was computed here. The
            # frontend can show it beside the reported figure without implying a
            # source wrote it.
            record["normalized"] = {
                "amount_per_week": {**self.normalized.as_dict(), "derived": True}
            }
        if self.ester:
            record["ester"] = self.ester
        if self.routes:
            record["routes"] = list(self.routes)
        if self.duration is not None:
            record["duration"] = self.duration.as_dict()
        if self.nuance:
            record["nuance"] = list(self.nuance)
        record.update(self.grounding.refs())
        return record

    def as_dossier(self) -> dict[str, Any]:
        return {**self.as_frontmatter(), **self.grounding.provenance()}

    def identity(self) -> tuple:
        """What has to match for two reports to be the same claim.

        Everything a reader would see. Two sources independently reporting
        300-500 mg/week of the undecylenate as performance use are one entry with
        two references; two reports differing by a single nuance line are two
        entries, because that line is the difference between "in experienced
        users" and not.
        """
        return (
            self.context,
            None if self.dose is None else tuple(sorted(self.dose.as_dict().items())),
            None if self.frequency is None else tuple(sorted(self.frequency.as_dict().items())),
            self.ester,
            tuple(sorted(self.routes)),
            None if self.duration is None else tuple(sorted(self.duration.as_dict().items())),
            tuple(sorted(note.casefold() for note in self.nuance)),
        )


@dataclass
class PharmacokineticValue:
    """One named PK parameter as one source reported it.

    Two entries for the same parameter with different figures is a correct
    result, not a bug to resolve. Sources disagree about half-lives; the schema
    lets them, and the frontend can say so.
    """

    parameter: str
    quantity: Quantity | None = None
    ester: str = ""
    grounding: Grounded = field(default_factory=Grounded)

    def as_frontmatter(self) -> dict[str, Any]:
        record: dict[str, Any] = {"parameter": self.parameter}
        if self.quantity is not None:
            record.update(self.quantity.as_dict())
        if self.ester:
            record["ester"] = self.ester
        record.update(self.grounding.refs())
        return record

    def as_dossier(self) -> dict[str, Any]:
        return {**self.as_frontmatter(), **self.grounding.provenance()}

    def identity(self) -> tuple:
        return (
            self.parameter,
            None if self.quantity is None else tuple(sorted(self.quantity.as_dict().items())),
            self.ester,
        )


@dataclass
class MonitoringMarker:
    """A marker the sources give a specific reason to watch for this compound.

    Not a bloodwork template. A marker missing from this list means the indexed
    corpus did not give a reason to watch it, which is a statement about the
    corpus and never about the compound.
    """

    marker: str
    category: str = ""
    relevance: str = ""
    grounding: Grounded = field(default_factory=Grounded)

    def as_frontmatter(self) -> dict[str, Any]:
        record: dict[str, Any] = {"marker": self.marker}
        if self.category:
            record["category"] = self.category
        if self.relevance:
            record["relevance"] = self.relevance
        record.update(self.grounding.refs())
        return record

    def as_dossier(self) -> dict[str, Any]:
        return {**self.as_frontmatter(), **self.grounding.provenance()}

    def identity(self) -> tuple:
        # `relevance` is an optional annotation *on* a marker, not part of which
        # marker this is. Keying on it published `tsh` twice on the liothyronine
        # report -- once graded "high" from one pair of passages and once ungraded
        # from another -- which reads to a consumer as two things to watch.
        return (self.marker, self.category)

    def reconcile(self, other: "MonitoringMarker") -> None:
        """Fold another entry for the same marker into this one.

        A grading only survives if the entries do not contradict each other. Two
        passages calling the same marker "high" and "low" have not established a
        relevance between them, and picking whichever arrived first would publish
        one source's judgement as though it were the corpus's.
        """
        if not self.relevance:
            self.relevance = other.relevance
        elif other.relevance and other.relevance != self.relevance:
            self.relevance = ""


@dataclass
class RiskDomain:
    """One broad system the corpus attributes a risk to, and the concerns named.

    A domain reaches the frontmatter only when a concern under it grounded. That
    is stricter than "the corpus mentions the heart somewhere", and deliberately:
    a domain with no named concern tells a reader nothing they can act on, and it
    is exactly the shape a model's general knowledge of a drug class produces.

    Absence carries the meaning every array in this block carries -- the indexed
    corpus did not provide sufficient evidence for this report to record it --
    and never "this compound has no risk in this domain". The two are
    distinguishable only because every domain is explicitly searched and the
    search is recorded; see ``StructuredMetadata.domain_coverage``.
    """

    domain: str
    concerns: list[Term] = field(default_factory=list)

    @property
    def grounding(self) -> Grounded:
        """The union of the concerns' provenance, which is the domain's own."""
        merged = Grounded()
        for concern in self.concerns:
            _absorb(merged, concern.grounding)
        return merged

    def as_frontmatter(self) -> dict[str, Any]:
        record: dict[str, Any] = {"domain": self.domain}
        record["concerns"] = [concern.id for concern in self.concerns]
        record.update(self.grounding.refs())
        return record

    def as_dossier(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "concerns": [concern.as_dossier() for concern in self.concerns],
            **self.grounding.provenance(),
        }

    def identity(self) -> tuple:
        return (self.domain, tuple(sorted(concern.id for concern in self.concerns)))


def merge_esters(esters: Sequence[Ester]) -> list[Ester]:
    """Collapse esters onto their canonical id, keeping every spelling seen.

    Separate from ``merge_entries`` because an ester carries two things a
    generic merge would drop: the alternative spellings the corpus used for it,
    and a full compound name that only some passages write.
    """
    merged: dict[str, Ester] = {}
    for ester in esters:
        existing = merged.get(ester.id)
        if existing is None:
            merged[ester.id] = ester
            continue
        _absorb(existing.grounding, ester.grounding)
        for alias in ester.aliases:
            if alias not in existing.aliases:
                existing.aliases.append(alias)
        if not existing.compound_name and ester.compound_name:
            existing.compound_name = ester.compound_name
    return list(merged.values())


def _absorb(existing: Grounded, other: Grounded) -> None:
    """Fold one item's provenance into another's, without losing a reference."""
    for identifier in other.evidence_ids:
        if identifier not in existing.evidence_ids:
            existing.evidence_ids.append(identifier)
    seen = {span.text for span in existing.spans}
    for span in other.spans:
        if span.text not in seen:
            seen.add(span.text)
            existing.spans.append(span)


def merge_entries(entries: Sequence[Any]) -> list[Any]:
    """Collapse entries whose structured meaning is identical, keeping every ref.

    Two sources reporting the same thing become one entry citing both. Anything
    that differs -- a nuance line, an ester, a duration -- stays two entries,
    because merging those would erase the difference to make the list shorter.
    """
    merged: dict[tuple, Any] = {}
    for entry in entries:
        key = entry.identity()
        existing = merged.get(key)
        if existing is None:
            merged[key] = entry
        else:
            _absorb(existing.grounding, entry.grounding)
            # An entry type that keys on less than all of its fields says how to
            # reconcile the rest; everything else merges only when identical and
            # has nothing left to settle.
            reconcile = getattr(existing, "reconcile", None)
            if reconcile is not None:
                reconcile(entry)
    return list(merged.values())


@dataclass
class StructuredMetadata:
    """Everything the metadata stage produced for one compound.

    Constructing this with no arguments is the correct result for a compound the
    corpus supports nothing for, and for a run where extraction failed. Either
    way the report still renders, with every array present and empty.
    """

    # A base frontmatter field rather than one of `METADATA_FIELDS`: it is
    # extracted and grounded here like everything else, but it is written beside
    # `name` and `aliases` at the top of the block, where it has been declared
    # since schema 3. `frontmatter()` therefore does not emit it -- the report
    # builder reads it from here and renders it in its own place.
    drug_classes: list[Term] = field(default_factory=list)
    routes: list[Term] = field(default_factory=list)
    forms: list[Term] = field(default_factory=list)
    primary_formulation: dict[str, Any] = field(default_factory=dict)
    esters: list[Ester] = field(default_factory=list)
    reported_dosing: list[DoseReport] = field(default_factory=list)
    pharmacokinetics: list[PharmacokineticValue] = field(default_factory=list)
    monitoring: list[MonitoringMarker] = field(default_factory=list)
    risk_domains: list[RiskDomain] = field(default_factory=list)
    # One record per defined risk domain, whether or not anything was emitted for
    # it. Without this the field's whole invariant -- that every domain was
    # explicitly searched -- is unverifiable from the outside, and a domain that
    # was searched and found nothing is indistinguishable from one that was never
    # explored. Not rendered into the frontmatter; a reader is shown findings,
    # and a reviewer is shown the search.
    domain_coverage: list[dict[str, Any]] = field(default_factory=list)
    # Not rendered into the frontmatter; the dossier and the debug artifacts hold
    # them so "the extractor proposed it and grounding refused it" stays
    # distinguishable from "nothing ever proposed it".
    rejected: list[dict[str, Any]] = field(default_factory=list)
    objectives: list[dict[str, Any]] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    model: str = ""
    error: str = ""
    # Items that reached a field only through the repair pass -- rejected on
    # the first pass, then accepted on a second call that was shown the
    # rejection reason. Counted rather than left implicit in `rejected`, so a
    # report where repair is doing real work is distinguishable from one where
    # it never fires.
    repaired: int = 0

    def frontmatter(self) -> dict[str, Any]:
        """The structured block, in render order, with nothing omitted.

        Every key in ``METADATA_FIELDS`` appears whether or not anything filled
        it, so a consumer can read ``document["esters"]`` without guarding, and
        an empty list is a real answer rather than a missing one.
        """
        record: dict[str, Any] = {
            "routes": [item.id for item in self.routes],
            "forms": [item.id for item in self.forms],
            "esters": [item.as_frontmatter() for item in self.esters],
            "reported_dosing": [item.as_frontmatter() for item in self.reported_dosing],
            "pharmacokinetics": [item.as_frontmatter() for item in self.pharmacokinetics],
            "monitoring": [item.as_frontmatter() for item in self.monitoring],
            "risk_domains": [item.as_frontmatter() for item in self.risk_domains],
        }
        if self.primary_formulation:
            # Optional in a way the others are not: most compounds have no
            # meaningful distinction between "the formulation this page is about"
            # and "the forms that exist", and an empty object would suggest one.
            record["primary_formulation"] = dict(self.primary_formulation)
        for name in UNPOPULATED_FIELDS:
            record[name] = []
        return {name: record[name] for name in METADATA_FIELDS if name in record}

    def fields(self) -> dict[str, Any]:
        """Every extracted item with its spans, for the dossier and the debug run.

        The frontmatter carries references; this carries the quotations behind
        them, which is what makes a reviewer able to check a figure without
        re-running anything.
        """
        return {
            "drug_classes": [item.as_dossier() for item in self.drug_classes],
            "routes": [item.as_dossier() for item in self.routes],
            "forms": [item.as_dossier() for item in self.forms],
            "primary_formulation": dict(self.primary_formulation),
            "esters": [item.as_dossier() for item in self.esters],
            "reported_dosing": [item.as_dossier() for item in self.reported_dosing],
            "pharmacokinetics": [item.as_dossier() for item in self.pharmacokinetics],
            "monitoring": [item.as_dossier() for item in self.monitoring],
            "risk_domains": [item.as_dossier() for item in self.risk_domains],
        }

    def dossier(self, *, schema_version: int) -> dict[str, Any]:
        record: dict[str, Any] = {
            "schema_version": schema_version,
            "model": self.model,
            "objectives": self.objectives,
            "fields": self.fields(),
            # The searched-and-empty record. A reviewer checking that every
            # domain was explored reads this, not the frontmatter -- the
            # frontmatter carries only what was found.
            "risk_domain_coverage": self.domain_coverage,
            "rejected": self.rejected,
            "evidence": self.evidence,
        }
        if self.error:
            record["error"] = self.error
        return record

    def counts(self) -> dict[str, int]:
        return {
            "drug_classes": len(self.drug_classes),
            "routes": len(self.routes),
            "forms": len(self.forms),
            "esters": len(self.esters),
            "reported_dosing": len(self.reported_dosing),
            "pharmacokinetics": len(self.pharmacokinetics),
            "monitoring": len(self.monitoring),
            "risk_domains": len(self.risk_domains),
        }

    @property
    def item_count(self) -> int:
        return sum(self.counts().values())


# -- corpus-facing policy -----------------------------------------------------
# The vocabularies above are contracts and live in code. These are editorial
# lists about how a corpus of transcripts and wiki pages happens to spell things,
# and they live in `config/metadata_objectives.yaml` for the same reason wiki
# page policy lives in `config/wiki_sources.yaml`: adding a route synonym or an
# ester spelling is a decision about the corpus, not a change to the pipeline.


@dataclass(frozen=True)
class Objective:
    """One metadata retrieval objective and the queries it expands to.

    The queries are deterministic templates, not a model's idea of what to
    search for. A planner that has to invent "trenbolone hexahydrobenzylcarbonate"
    from the compound name will not, and the whole point of this path is finding
    the ester forms the prose never mentioned.
    """

    id: str
    description: str = ""
    queries: tuple[str, ...] = ()


@dataclass(frozen=True)
class RiskDomainPolicy:
    """One risk domain's retrieval queries and the concerns it recognises.

    The domain names are a closed contract and live in ``RISK_DOMAINS``. What a
    domain is *searched for*, and what a concern under it may be called, is
    corpus spelling policy and lives beside the other objectives -- so adding
    "endothelial function" to the cardiovascular queries is an editorial decision
    about this corpus rather than a change to what a consumer may switch on.

    A domain with no queries of its own is a domain that is not really being
    explored, which is why the loader refuses to invent them.
    """

    domain: str
    description: str = ""
    queries: tuple[str, ...] = ()
    # concern id -> the ways a source might write it
    concerns: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class MetadataPolicy:
    """Spelling and vocabulary policy for one corpus.

    Every mapping here answers "how might a source have written this", never
    "what is true of this compound". An ester listed in ``ester_vocabulary`` is
    one this code knows how to normalize an id for; it is not an ester any
    compound has, and nothing is ever emitted because it appears here.
    """

    objectives: tuple[Objective, ...] = ()
    # canonical ester id -> display name
    ester_vocabulary: dict[str, str] = field(default_factory=dict)
    # squashed spelling variant -> canonical ester id
    ester_variants: dict[str, str] = field(default_factory=dict)
    # ids a source files under "ester" that are not one. A base is the
    # unesterified compound, and a suspension is a carrier; both are written
    # into ester tables by sources that mean "form". This is the one place a
    # structured field contradicts a source rather than preserving it, because
    # `esters[]` is a consumer contract and neither is a member of it.
    not_esters: frozenset[str] = frozenset()
    # canonical id -> the ways a source might write it
    routes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    forms: dict[str, tuple[str, ...]] = field(default_factory=dict)
    drug_classes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    dose_units: dict[str, tuple[str, ...]] = field(default_factory=dict)
    pk_parameters: dict[str, tuple[str, ...]] = field(default_factory=dict)
    pk_units: dict[str, tuple[str, ...]] = field(default_factory=dict)
    duration_units: dict[str, tuple[str, ...]] = field(default_factory=dict)
    markers: dict[str, tuple[str, ...]] = field(default_factory=dict)
    marker_categories: dict[str, str] = field(default_factory=dict)
    # canonical domain id -> its queries and concern vocabulary, in the order
    # `RISK_DOMAINS` declares them so a run explores them the same way twice.
    risk_domains: dict[str, RiskDomainPolicy] = field(default_factory=dict)
    # A dose is a human dose only when the evidence says a human took it.
    human_terms: tuple[str, ...] = ()
    animal_terms: tuple[str, ...] = ()
    # Entity labels that atomic facts carry and that are not substances. The
    # fact extractor is asked for "the substances, hormones, biomarkers, organs,
    # or outcomes the fact concerns", so its labels are a mixed bag, and only the
    # substance half of it may be used as a locality vocabulary. Organs and
    # outcomes are named here because a passage saying "oral tablets, and it will
    # wreck your sleep" must not lose its route to the word `sleep`.
    non_substance_entities: tuple[str, ...] = ()


def _term_map(raw: Any, *, keys: Sequence[str] = ()) -> dict[str, tuple[str, ...]]:
    """Read a ``{canonical: [spellings]}`` block, restricted to known keys."""
    allowed = {key for key in keys} if keys else None
    out: dict[str, tuple[str, ...]] = {}
    if not isinstance(raw, dict):
        return out
    for key, values in raw.items():
        identifier = str(key).strip()
        if not identifier or (allowed is not None and identifier not in allowed):
            continue
        spellings = strings(values, limit=24) or [identifier.replace("_", " ")]
        out[identifier] = tuple(spellings)
    return out


def load_policy(path: Any) -> MetadataPolicy:
    """Load ``config/metadata_objectives.yaml``.

    A missing file yields an empty policy rather than an exception. Empty means
    the vocabularies gate everything shut, so a misconfigured run produces no
    metadata instead of ungrounded metadata -- which is the safer of the two
    failures by a wide margin.
    """
    import yaml  # local: keeps the schema module importable without the loader

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, AttributeError):
        return MetadataPolicy()
    if not isinstance(raw, dict):
        return MetadataPolicy()

    objectives: list[Objective] = []
    for item in raw.get("objectives") or []:
        if not isinstance(item, dict) or not str(item.get("id") or "").strip():
            continue
        objectives.append(
            Objective(
                id=str(item["id"]).strip(),
                description=" ".join(str(item.get("description") or "").split()),
                queries=tuple(strings(item.get("queries"), limit=200)),
            )
        )

    esters = raw.get("esters") if isinstance(raw.get("esters"), dict) else {}
    vocabulary: dict[str, str] = {}
    for key, value in (esters.get("vocabulary") or {}).items():
        identifier = _plain(str(key))
        if _ESTER_ID.match(identifier):
            vocabulary[identifier] = display_name(str(value) or key)
    variants: dict[str, str] = {}
    for key, value in (esters.get("variants") or {}).items():
        target = _plain(str(value))
        source = _plain(str(key))
        if source and _ESTER_ID.match(target):
            variants[source] = target
    refused = frozenset(
        identifier
        for identifier in (_plain(str(item)) for item in (esters.get("not_esters") or []))
        if identifier
    )

    markers = _term_map(raw.get("monitoring_markers"))
    categories = {
        str(key).strip(): str(value).strip()
        for key, value in (raw.get("marker_categories") or {}).items()
        if str(key).strip() and str(value).strip()
    }

    routes = _term_map(raw.get("routes"))
    forms = _term_map(raw.get("forms"))
    drug_classes = _term_map(raw.get("drug_classes"))

    # Read in `RISK_DOMAINS` order rather than the file's, so the order a run
    # explores its domains in is the contract's order and not an editing
    # accident. A domain the file does not describe is skipped: it has no
    # queries, and a domain with no queries is one nothing would search for.
    domains: dict[str, RiskDomainPolicy] = {}
    configured = raw.get("risk_domains") if isinstance(raw.get("risk_domains"), dict) else {}
    for domain in RISK_DOMAINS:
        spec = configured.get(domain)
        if not isinstance(spec, dict):
            continue
        queries = tuple(strings(spec.get("queries"), limit=40))
        concerns = _term_map(spec.get("concerns"))
        if not queries or not concerns:
            continue
        domains[domain] = RiskDomainPolicy(
            domain=domain,
            description=" ".join(str(spec.get("description") or "").split()),
            queries=queries,
            concerns=concerns,
        )

    return MetadataPolicy(
        objectives=tuple(objectives),
        ester_vocabulary=vocabulary,
        ester_variants=variants,
        not_esters=refused,
        routes=routes,
        forms=forms,
        drug_classes=drug_classes,
        dose_units=_term_map(raw.get("dose_units"), keys=DOSE_UNITS),
        pk_parameters=_term_map(raw.get("pk_parameters"), keys=PK_PARAMETERS),
        pk_units=_term_map(raw.get("pk_units"), keys=PK_UNITS),
        duration_units=_term_map(raw.get("duration_units"), keys=DURATION_UNITS),
        markers=markers,
        marker_categories=categories,
        risk_domains=domains,
        human_terms=tuple(strings(raw.get("human_terms"), limit=64)),
        animal_terms=tuple(strings(raw.get("animal_terms"), limit=64)),
        non_substance_entities=tuple(
            strings(raw.get("non_substance_entities"), limit=400)
        ),
    )

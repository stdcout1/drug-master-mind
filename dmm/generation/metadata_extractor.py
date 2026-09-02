"""The structured-metadata stage.

A sixth operation beside planning, coverage, reranking, organizing and writing,
and deliberately not part of any of them. The section writer's job is prose and
it keeps that job; this reads the corpus again, for different things, and answers
in fields.

It has its own retrieval for one reason. The writer sees whichever passages won
a section's budget, and a report about trenbolone can be entirely correct while
mentioning only the acetate — because that is what the passages it was handed
happened to discuss. The corpus documents the enanthate and the
hexahydrobenzylcarbonate too. Scraping the finished Markdown would find one of
three; asking retrieval directly, with queries named after the thing being
looked for, finds all three. The same argument holds for dosing: five sources
reporting five different ranges is five entries here, where the prose reasonably
picked one to discuss.

The shape is deliberately small:

    objectives (deterministic queries)
        -> one hybrid retrieval per objective, reusing the existing retriever
        -> one union, labelled E1..En once
        -> one structured model call per objective
        -> deterministic grounding, which rejects most of what goes wrong
        -> StructuredMetadata

Two things it does not do. It does not read generated prose, ever — the writer's
output is downstream content and cannot ground anything. And it does not receive
``PED.md``: the objectives already encode what a performance-focused reader wants
to know, and an extractor that never sees the audience document cannot be talked
into answering from it. That guard is structural rather than a line in a prompt,
which is the same way the rest of this pipeline keeps PED.md out of its claims.

Retrieval tuning is not touched. Each objective calls ``retriever.retrieve``
with its own query list and its own ``limit``; ``span_reserve``,
``max_items_per_source``, the fusion mode, the channel weights and hydration all
come off the retriever exactly as a section's retrieval leaves them. Recall here
comes from asking more questions, not from loosening anything.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Mapping, Sequence

from dmm.config import Config
from dmm.debug import DebugWriter
from dmm.generation.metadata import (
    DOSE_CONTEXTS,
    FREQUENCY_PERIODS,
    LAB_DIRECTIONS,
    MetadataPolicy,
    Objective,
    PK_PARAMETERS,
    PK_UNITS,
    RISK_DOMAINS,
    RiskDomain,
    RiskDomainPolicy,
    StructuredMetadata,
    Term,
    load_policy,
    merge_entries,
    merge_esters,
)
from dmm.generation.metadata_grounding import (
    names_compound,
    substance_entities,
    term_in,
    validate_dose,
    validate_ester,
    validate_lab_interference,
    validate_marker,
    validate_pk,
    validate_term,
)
from dmm.generation.prompts import format_evidence
from dmm.models.ollama_client import LocalLLM
from dmm.retrieval.hybrid_retriever import Evidence, RetrievalRun

# The debug "section" this stage writes under. DebugWriter slugifies whatever it
# is given, so this lands in debug/<drug>/metadata/ beside the nine sections.
DEBUG_SECTION = "metadata"

_STRINGS = {"type": "array", "items": {"type": "string"}}
# `evidence_ids` empty is a claim with no citation at all, and an empty array
# satisfies `"required": [..., "evidence_ids", ...]` just as well as a full
# one -- `required` only asks the key to exist. Measured: five risk-domain
# concerns on one trenbolone run cited nothing and were refused as "no valid
# evidence cited", the model reciting what it already knew rather than
# reading the passages. `minItems` stops that at the grammar, the same way
# the dose amount's `unit` became schema-required rather than merely
# requested in the prompt (see `_DOSE_AMOUNT`, measured there too).
_CITED_EVIDENCE = {"type": "array", "items": {"type": "string"}, "minItems": 1}
# `supporting_spans` empty is refused the same way, one check later in
# `base()` -- the schema constraint just moves that refusal earlier rather
# than paying for a wasted grounding pass on an item the model submitted with
# nothing to quote.
_PROVENANCE = {"evidence_ids": _CITED_EVIDENCE, "supporting_spans": _CITED_EVIDENCE}
_AMOUNT = {
    "type": "object",
    "properties": {
        "value": {"type": "number"},
        "min": {"type": "number"},
        "max": {"type": "number"},
        "unit": {"type": "string"},
    },
}

# The dose's unit is required, in the grammar and not only in the prompt.
# Measured: with the unit merely described, a run returned twelve real dose
# entries -- right numbers, right frequencies, right passages -- and no `unit` on
# any of them, so every one was refused as "no amount with a supported unit".
# Prompt text competes for attention; a required field does not.
_DOSE_AMOUNT = {**_AMOUNT, "required": ["unit"]}

IDENTITY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "esters": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "compound_name": {"type": "string"},
                    "aliases": _STRINGS,
                    **_PROVENANCE,
                },
                "required": ["name", "evidence_ids", "supporting_spans"],
            },
        },
        # `route` and `form`, not `id`. Measured: beside `evidence_ids`, a field
        # called `id` reads as "the identifier of the evidence", and a metformin
        # run answered with `{"id": "E2", "supporting_spans": ["Use: Oral
        # biguanide"]}` for every route it found. The span was right and the
        # field was the evidence label, so every route was discarded as an
        # unknown term.
        "routes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"route": {"type": "string"}, **_PROVENANCE},
                "required": ["route", "evidence_ids", "supporting_spans"],
            },
        },
        "forms": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"form": {"type": "string"}, **_PROVENANCE},
                "required": ["form", "evidence_ids", "supporting_spans"],
            },
        },
        # `drug_class`, for the same reason `route` and `form` are not `id`.
        "drug_classes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"drug_class": {"type": "string"}, **_PROVENANCE},
                "required": ["drug_class", "evidence_ids", "supporting_spans"],
            },
        },
        "primary_formulation": {
            "type": "object",
            "properties": {"ester": {"type": "string"}, **_PROVENANCE},
        },
    },
    "required": ["esters", "routes", "forms", "drug_classes"],
}

DOSING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reported_dosing": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "context": {"type": "string", "enum": list(DOSE_CONTEXTS)},
                    "reported_text": {"type": "string"},
                    "dose": _DOSE_AMOUNT,
                    "frequency": {
                        "type": "object",
                        "properties": {
                            "count": {"type": "number"},
                            "period": {"type": "string", "enum": list(FREQUENCY_PERIODS)},
                            "every": {"type": "number"},
                            "unit": {"type": "string", "enum": list(FREQUENCY_PERIODS)},
                        },
                    },
                    "duration": _AMOUNT,
                    "ester": {"type": "string"},
                    "routes": _STRINGS,
                    "nuance": _STRINGS,
                    **_PROVENANCE,
                },
                "required": ["context", "dose", "evidence_ids", "supporting_spans"],
            },
        }
    },
    "required": ["reported_dosing"],
}

def pharmacology_schema(markers: Sequence[str]) -> dict[str, Any]:
    """The pharmacokinetics/monitoring grammar, with `marker` closed over the
    configured vocabulary.

    Built per call, the same way `risk_domain_schema` closes `concern` over its
    domain's list: every other closed field here (`parameter`, dose `unit` and
    `context` elsewhere) is already an enum, and a free-string `marker` was the
    one gap. The prompt says "hematocrit, hemoglobin ... and similar" and the
    model answers with exactly that -- "liver enzymes", "glycosylated
    hemoglobin", "red blood cell numbers" -- correct facts that
    `metadata_grounding` then refuses as "not a known marker" because a free
    string was never going to land on the vocabulary's spelling. Grammar-level
    enums do not have that failure mode: the marker passes for `parameter`,
    `context` and every risk-domain `concern` are effectively zero. Measured:
    60 of the 121 traced rejections in `debug/*/metadata/metadata_rejected.json`
    were this class.
    """
    return {
        "type": "object",
        "properties": {
            "pharmacokinetics": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "parameter": {"type": "string", "enum": list(PK_PARAMETERS)},
                        "value": {"type": "number"},
                        "min": {"type": "number"},
                        "max": {"type": "number"},
                        "unit": {"type": "string", "enum": list(PK_UNITS)},
                        "ester": {"type": "string"},
                        **_PROVENANCE,
                    },
                    "required": ["parameter", "unit", "evidence_ids", "supporting_spans"],
                },
            },
            "monitoring": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "marker": {"type": "string", "enum": list(markers)},
                        "relevance": {"type": "string"},
                        **_PROVENANCE,
                    },
                    "required": ["marker", "evidence_ids", "supporting_spans"],
                },
            },
        },
        "required": ["pharmacokinetics", "monitoring"],
    }


def lab_interference_schema(markers: Sequence[str]) -> dict[str, Any]:
    """The lab-interference grammar, `marker` closed the same way as
    :func:`pharmacology_schema` and for the same measured reason.
    """
    return {
        "type": "object",
        "properties": {
            "lab_interferences": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "marker": {"type": "string", "enum": list(markers)},
                        "direction": {"type": "string", "enum": list(LAB_DIRECTIONS)},
                        "assay": {"type": "string"},
                        **_PROVENANCE,
                    },
                    "required": ["marker", "evidence_ids", "supporting_spans"],
                },
            }
        },
        "required": ["lab_interferences"],
    }


def risk_domain_schema(concerns: Sequence[str]) -> dict[str, Any]:
    """One domain's response grammar, with its own concern list as the enum.

    Built per domain rather than shared, because the vocabulary is what makes the
    answer checkable: a model asked for "cardiovascular concerns" from a list of
    eight can answer with one of them or with nothing, and both are useful. Given
    a free string it answers with a sentence, and a sentence has no id.
    """
    return {
        "type": "object",
        "properties": {
            "concerns": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "concern": {"type": "string", "enum": list(concerns)},
                        **_PROVENANCE,
                    },
                    "required": ["concern", "evidence_ids", "supporting_spans"],
                },
            }
        },
        "required": ["concerns"],
    }


METADATA_SYSTEM = (
    "You extract structured metadata from retrieved source passages about drugs, "
    "hormones, and performance-enhancing substances. You report what the passages "
    "say, in fields, with the exact wording quoted. You never add information from "
    "your own knowledge of a compound or its drug class, and you never write prose."
)

# Repeated at the head of every pass. These are the failures the grounding code
# then refuses, stated up front so the model is not spending its output on
# candidates that cannot survive.
COMMON_RULES = """RULES THAT APPLY TO EVERYTHING YOU EXTRACT

Every item must cite the evidence it came from and quote it.

- `evidence_ids`: the [E-numbers] of the passages that say it. Use only IDs listed below.
- `supporting_spans`: short phrases COPIED word for word from those passages. Copy them; do not \
reconstruct them from memory and do not tidy them up.

Both are checked automatically against the evidence. An item whose spans are not found, whose \
numbers are not in the evidence, or whose terminology is not in the evidence, is discarded. \
Extracting nothing is a correct answer. Extracting something the passages do not say is not, and \
it will be thrown away regardless.

Do not use general knowledge about this compound or the class it belongs to. If you know something \
about {drug} that is not in the passages below, it does not go in your answer. If the passages \
contain nothing for a field, return an empty list for it.

EVIDENCE:
{evidence}"""

IDENTITY_PROMPT = """From the passages below, extract the identity metadata for {drug}.

{common}

EXTRACT

`esters`: every ester form of the parent compound that these passages support — not only the one \
this report is named after. If the passages document an acetate, an enanthate and a \
hexahydrobenzylcarbonate, all three belong here even if the report is titled after just one of \
them. For each: `name` is the ester alone ("Enanthate", "Undecylenate"), `compound_name` is the \
full name if a passage writes one ("Boldenone undecylenate"), and `aliases` holds any other \
spelling a passage used for THAT SAME ester.

One entry per ester. An alias is an alternative spelling of the ester in that entry — \
"hexahydrobenzyl carbonate" and "hexahydrobenzylcarbonate" are one ester written two ways. A \
DIFFERENT ester is never an alias: if the passages mention an acetate and a \
hexahydrobenzylcarbonate, that is two entries, not one entry with the other listed underneath it.

Many compounds have no esters at all — orals, peptides, and anything that is not esterified. For \
those, `esters` is an empty list. Do not put a route, a formulation, or a placeholder like "none" \
in it.

`routes`: how the passages say it is administered. Use: intramuscular, subcutaneous, oral, \
sublingual, buccal, transdermal, intranasal, intravenous, inhaled, injection. Only routes a passage \
actually states — knowing that a compound is normally oral is not evidence that these passages say \
so. Use `injection` when a passage says only that it is injected without saying where; that is less \
than "intramuscular" but it is more than nothing, and it is what the passage said.

`forms`: the physical formulations the passages describe. Use one of: tablet, capsule, \
injectable_oil, injectable_solution, injectable_suspension, lyophilized_powder, oral_solution, \
oral_suspension, transdermal_gel, transdermal_patch, transdermal_cream, nasal_spray, troche, pellet.

`drug_classes`: what the passages say {drug} *is*. A class statement is a definition — "Trenbolone \
is a 19-nor anabolic androgenic steroid", "Metformin is an oral biguanide" — and the span you quote \
must be one, naming {drug} and its class together.

Use one of: anabolic_androgenic_steroid, androgen, nortestosterone_derivative, dht_derivative, \
testosterone_derivative, progestin, prohormone, designer_steroid, sarm, serm, aromatase_inhibitor, \
five_alpha_reductase_inhibitor, gonadotropin, peptide, bioregulator, growth_factor, \
growth_hormone_secretagogue, glp1_receptor_agonist, insulin_analog, thyroid_hormone, \
glucocorticoid, beta2_agonist, stimulant, eugeroic, nootropic, racetam, cholinergic, \
dopamine_agonist, prolactin_inhibitor, ssri, benzodiazepine, opioid, nsaid, antihistamine, \
pde5_inhibitor, biguanide, sglt2_inhibitor, statin, diuretic, ampk_activator, ppar_agonist, \
myostatin_inhibitor, antioxidant, adaptogen, herbal_extract, amino_acid, fatty_acid, vitamin, \
mineral, probiotic.

A compound may belong to several: a 19-nor anabolic steroid is both \
`anabolic_androgenic_steroid` and `nortestosterone_derivative`, and both belong here if the \
passages say both.

Three things that are not this compound's class, and are the ways this field goes wrong:

- A drug taken ALONGSIDE it. "Run an aromatase inhibitor with it" is a sentence about a different \
substance. So is "stack it with a SARM".
- Something it AFFECTS or is compared to. "Suppresses gonadotropins", "stronger than testosterone" \
and "raises liver enzymes" are not classes of {drug}.
- What you already know. If the passages never say what {drug} is, return an empty list. That is a \
correct answer and a common one.

Each entry in `routes` and `forms` names the route or the form in its own field — `{{"route": \
"oral", ...}}` and `{{"form": "tablet", ...}}` — and cites its evidence separately in \
`evidence_ids`. Never put an evidence label such as E12 in the `route` or `form` field.

The span you quote must be about {drug}. These passages discuss other substances alongside it, and \
a phrase like "injectable testosterone" or "oral anavar" describes that other substance — it is not \
evidence about {drug} however close to it the sentence sits. Quote the phrase that says how {drug} \
itself is given.

`primary_formulation`: only if the passages distinguish the form this compound is *usually* sold or \
discussed as from the other forms that exist. If they do not, omit it entirely.

Return JSON with keys: esters, routes, forms, drug_classes, primary_formulation."""

DOSING_PROMPT = """From the passages below, extract every reported human dose of {drug}.

{common}

THIS IS A RECORD OF WHAT SOURCES REPORT. IT IS NOT A RECOMMENDATION.

Extract each report separately, as the source gave it. Three passages reporting 200-300 mg/week, \
300-500 mg/week and 500 mg/week are three entries. Do not merge them into 200-500, do not average \
them into 350, and do not decide which one is right.

`context`: what the evidence actually represents. Read the passage, not the kind of document it \
came from — a transcript can quote a clinical study and a forum wiki can summarise approved \
prescribing information. Choose exactly one:

- `approved_human` — an approved indication or prescribing information for people
- `off_label_human` — prescribed to people for something other than the approved use
- `clinical_trial` — a dose given to participants in a study
- `case_report` — a single published patient
- `observational` — a survey or cohort describing what a population was taking
- `performance_use_report` — a source describing common bodybuilding or performance practice
- `community_report` — a forum, wiki or community account
- `author_opinion` — the speaker or author describing what they themselves use or advise

If you cannot tell which of these a passage represents, leave the dose out. A guessed context is \
worse than a missing entry.

ONLY HUMAN DOSES. Animal dosing is not a reported human dose and must never appear here. A passage \
saying rats received 5 mg/kg/day is legitimate evidence about toxicology and it belongs in the \
report elsewhere — it does not belong in this list, under any context value. Leave out any dose the \
passage gives to an animal, and say so in the span you quote if the passage does.

A passage does not have to use the word "human" for the dose to be one. A cycle template, a weekly \
protocol, a tiered range for beginners and advanced users, or a recommendation to a listener is \
about people. Extract those.

`dose`: the amount as written. A range stays a range (`min` and `max`); a single figure is `value`.

`unit` is one of: mcg, mg, g, IU for an absolute amount, or mcg/kg, mg/kg, g/kg, IU/kg, mcg/lb, \
mg/lb, g/lb, IU/lb when the source states the dose per unit of body weight. Use the per-weight unit \
whenever the source does — "half a milligram per pound of body weight" is `0.5` with unit `mg/lb`. \
Do not multiply it out, and do not convert pounds to kilograms; report the figure and the unit the \
source used.

When a passage states a per-body-weight rule and then works it out for an example weight — \
"no more than one milligram per pound, so at 225 pounds that is 225 milligrams a week" — the RULE is \
what the source is claiming and it is the entry to extract: `1` with unit `mg/lb`. The worked \
numbers illustrate the rule for one body weight; they are not three separate dose reports, and \
recording them as such loses the claim and invents a precision about 225-pound readers that the \
source did not intend.

`frequency`: how often, and ONLY if a passage says. Use `{{"count": 1, "period": "week"}}` for once \
a week, `{{"count": 2, "period": "day"}}` for twice a day, `{{"every": 2, "unit": "day"}}` for every \
other day. If the passage gives an amount and no schedule, omit `frequency` entirely. Do not guess \
one.

Do NOT calculate weekly totals. Give the amount and the frequency exactly as the passage states \
them; the weekly figure is computed afterwards from what you extract.

`reported_text`: the shortest phrase from the passage that carries the dose.

`ester`, `routes`, `duration`: fill these in when the passage attaches the dose to a specific ester, \
a route of administration, or a length of use. Omit any of them the passage does not state.

`routes` is a list, because sources name more than one: "50 to 75 milligrams intramuscularly or \
subcutaneously weekly" gives `["intramuscular", "subcutaneous"]`. Use the same route names as \
above — intramuscular, subcutaneous, oral, sublingual, buccal, transdermal, intranasal, \
intravenous, inhaled, injection. Use `injection` when the passage says only that it is injected \
without saying where.

`nuance`: short notes carrying context that the numbers alone lose — that the range is described \
for experienced users, that it was reported alongside testosterone, that the author distinguishes \
it from a lower starting range. Each note must be traceable to the passage you cited. Do not write \
notes of your own.

Return JSON with key: reported_dosing."""

PHARMACOLOGY_PROMPT = """From the passages below, extract the pharmacokinetic figures and the \
monitoring markers for {drug}.

{common}

`pharmacokinetics`: named figures, one entry each. `parameter` must be one the passage itself \
names. Use: half_life, terminal_half_life, active_life, release_duration, duration_of_action, \
time_to_peak, clearance, bioavailability.

These are different quantities and must not be merged. A passage reporting "active life: 2-3 days" \
gives you `active_life`, and it tells you nothing about a terminal half-life. If another passage \
reports "terminal half-life: 8 days", that is a second entry. Two passages giving different \
figures for the same parameter are two entries — sources disagree, and recording both is the \
correct answer.

Give `value`, or `min` and `max` for a range, plus `unit` (hour, day, week, month, percent, L/h, \
mL/min). Add `ester` when the passage attributes the figure to a specific ester.

`monitoring`: markers these passages give a specific reason to watch for THIS compound. Not a \
general bloodwork panel — a marker belongs here only because a passage connects it to this \
substance. `marker` is one id from a fixed list you are given below the field — hematocrit, \
hemoglobin, blood_pressure, hdl, ldl, triglycerides, ast, alt, creatinine, cystatin_c, uacr, \
estradiol, testosterone, prolactin, igf_1, fasting_glucose, hba1c, tsh, free_t3, free_t4, and \
others. A passage that says "liver enzymes" or "glycosylated hemoglobin" is naming a marker on \
the list under a different word — pick the listed id it means (ast/alt, hba1c), never a new \
spelling of your own. `relevance` is optional and may be high, moderate, or low.

Return JSON with keys: pharmacokinetics, monitoring."""

LAB_INTERFERENCE_PROMPT = """From the passages below, extract the cases where {drug} changes what a \
laboratory result MEANS.

{common}

This is a narrow field. It records only cases where the compound alters or interferes with the \
*interpretation* of a measurement — the assay reads a value that is not the true one, or cannot be \
trusted at all.

Three things are NOT this, and all three are commoner than interference in these passages:

- An actual change in the marker. "It raises hematocrit" is the compound doing something to the \
blood, not the test misreading it. That is not an interference, however large the change is.
- A recommendation to watch a marker. That is monitoring, and it belongs elsewhere.
- General risk to an organ or a system. That belongs elsewhere too.

Extract an entry ONLY when a passage says something about the measurement itself: that it \
interferes with an assay, cross-reacts, reads falsely high or falsely low, gives a false positive \
or a false negative, or cannot be interpreted while the compound is being used.

`marker` is the laboratory value affected, one id from the same fixed list `pharmacology` uses — \
hematocrit, psa, estradiol, testosterone, tsh, creatinine, and others. Pick the listed id the \
passage means; never write a spelling of your own.

`direction` is which way the reading moves, and ONLY if the passage says: `falsely_high`, \
`falsely_low`, `unreliable` when it says the result cannot be trusted without saying which way, or \
`unknown_direction` when it says an interference exists and nothing more. Do not work the \
direction out from what you know about the assay.

`assay` is the name of the test the passage names, copied from it — "immunoassay", "LC-MS/MS", \
"direct RIA". Omit it when the passage names none.

If these passages describe no interference with a measurement, return an empty list. That is the \
common answer and it is a correct one.

Return JSON with key: lab_interferences."""

RISK_DOMAIN_PROMPT = """From the passages below, extract what they report about the \
{domain_label} effects of {drug}.

{common}

`concerns`: the specific {domain_label} concerns these passages attribute to {drug}. Use only \
these ids:

{concerns}

Each concern must be something a passage states about {drug} itself. Two ways this goes wrong, and \
both are common in passages that discuss several substances at once:

- A concern belonging to a DIFFERENT drug the passage mentions. "Run it with an aromatase \
inhibitor because that will wreck your lipids" is a sentence about the other drug.
- A concern you know about this compound, or about the class it belongs to, that these passages do \
not state. If the passages say nothing about {drug} in this area, return an empty list.

An empty list is the expected answer for most compounds in most domains, and it is recorded as \
"these passages did not say" — never as "this compound is safe here". Extracting a concern the \
passages do not support is the one answer that cannot be corrected later.

Return JSON with key: concerns."""

# Appended after the objective's own prompt for one repair call, the only
# extra context a repair pass gets beyond what the first pass already had.
# The claim-repair pass over written prose (`claim_check.py`) rewrites prose
# around a specific missing detail; this instead re-asks the whole objective,
# because every field here is a small structured list, not a paragraph, and
# re-answering the field costs one call rather than a rewrite would.
#
# Every rejection shown here already carries a reason the grounding layer
# computed deterministically -- "the marker is not in the cited evidence",
# "the quoted span states no amount in mg" -- so the model is not guessing at
# what went wrong; it is told directly, and the two ways to respond to it are
# named directly: cite different evidence, or leave it out.
REPAIR_ADDENDUM = """A pass over this exact evidence already ran and proposed some items that were \
refused. Each was refused for a stated, specific reason -- read it before answering again.

REFUSED LAST TIME:
{rejected}

Give your full answer again, in the format already described above. Do not repeat a refused \
item's exact citation. If you still believe the claim is true, support it properly this time: cite \
a different evidence id, or quote a different exact span that actually says it. If nothing in the \
evidence supports it, leave it out rather than repeating it -- an empty answer for that one item is \
correct when the evidence does not say it."""


def _format_rejected(rejected: Sequence[Mapping[str, Any]], *, limit: int) -> str:
    lines = []
    for item in rejected[:limit]:
        value = item.get("value")
        ids = ", ".join(item.get("evidence_ids") or []) or "none"
        lines.append(f"- {value!r} (cited {ids}): refused because {item.get('reason')}")
    return "\n".join(lines)


PROMPTS: dict[str, str] = {
    "identity": IDENTITY_PROMPT,
    "dosing": DOSING_PROMPT,
    "pharmacology": PHARMACOLOGY_PROMPT,
    "lab_interference": LAB_INTERFERENCE_PROMPT,
}
SCHEMAS: dict[str, dict[str, Any]] = {
    "identity": IDENTITY_SCHEMA,
    "dosing": DOSING_SCHEMA,
}

# `pharmacology` and `lab_interference` are not here: their `marker` enum is
# closed over the configured vocabulary at call time (see `_schema_for`), not
# fixed at import time like the schemas above.
_MARKER_OBJECTIVES = frozenset({"pharmacology", "lab_interference"})

# Property names only, so `SCHEMA_KEYS` below can see `pharmacology` and
# `lab_interference`'s top-level keys without needing a real marker list.
_SCHEMA_TEMPLATES: dict[str, dict[str, Any]] = {
    **SCHEMAS,
    "pharmacology": pharmacology_schema(()),
    "lab_interference": lab_interference_schema(()),
}

# Objective ids for the per-domain risk passes. Prefixed rather than bare so a
# domain called `dosing` could never collide with the objective of that name, and
# so the extract loop can tell the two kinds of pass apart by their id alone.
RISK_OBJECTIVE_PREFIX = "risk:"


def risk_objectives(policy: MetadataPolicy) -> list[Objective]:
    """One retrieval objective per configured risk domain, in contract order.

    A domain is a retrieval and extraction operation of its own rather than
    another field appended to a generic prompt. Systematic coverage is the point
    of the feature, and a generic instruction cannot deliver it: what comes back
    is whatever the passages in front of the model happened to mention. Each
    domain is searched with queries named after the domain and asked about on its
    own.
    """
    return [
        Objective(
            id=f"{RISK_OBJECTIVE_PREFIX}{spec.domain}",
            description=spec.description,
            queries=spec.queries,
        )
        for spec in policy.risk_domains.values()
    ]


def domain_of(objective_id: str) -> str:
    """The domain a risk objective explores, or "" for any other objective."""
    if not objective_id.startswith(RISK_OBJECTIVE_PREFIX):
        return ""
    domain = objective_id[len(RISK_OBJECTIVE_PREFIX) :]
    return domain if domain in RISK_DOMAINS else ""


# Every top-level key any pass may answer with. Used to tell "the envelope is
# missing" from "the envelope is here and that field is empty".
SCHEMA_KEYS: frozenset[str] = frozenset(
    key for schema in _SCHEMA_TEMPLATES.values() for key in schema["properties"]
)


def expand_queries(objective: Objective, drug: str, aliases: Sequence[str], limit: int) -> list[str]:
    """Objective templates, filled with the compound and its first few aliases.

    The same expansion ``expand_seeds`` performs for a section's seed queries.
    The alias list matters more here than anywhere else in the pipeline: the
    catalog already records "Boldenone Undecylenate" and "Trenbolone Acetate" as
    alternative names, so each alias is also issued as a bare query — a name that
    contains an ester is the most direct route to the passages that discuss it.

    Order is what makes the ``limit`` survivable, and it used to be the wrong way
    round. Expanding template-major — every name for template one, then every
    name for template two — spends the budget on the first third of the list: at
    a limit of 40 with three names, a compound with two aliases issued 13 of the
    identity objective's templates and never asked about its routes, its
    concentration or its class at all. The bare names go first because they are
    the highest-yield queries in the list, then every template for the compound
    itself, then the aliases with whatever budget is left. An objective's whole
    question is now asked about the compound the report is for.
    """
    names = [drug, *[alias for alias in aliases if alias.lower() != drug.lower()]][:3]
    queries: list[str] = list(names)
    for name in names:
        for template in objective.queries:
            queries.append(template.format(drug=name).strip())
    seen: set[str] = set()
    unique: list[str] = []
    for query in queries:
        key = " ".join(query.lower().split())
        if key and key not in seen:
            seen.add(key)
            unique.append(query.strip())
        if len(unique) >= limit:
            break
    return unique


def merge_objective_runs(runs: Sequence[tuple[str, RetrievalRun]], limit: int) -> list[Evidence]:
    """One evidence set out of several objectives, with one set of labels.

    Round-robin rather than by score, so no objective is starved by another's
    stronger passages: the dosing queries keep their answers even when the
    identity queries found the passages the fusion scores like best. Each
    objective's own selection already ran; this only decides the order and mints
    the labels.

    Query attribution is merged across the runs that found the same document.
    Each ``retrieve`` call builds its own ``Evidence`` objects, so a passage all
    three objectives ranked would otherwise be recorded as having been found by
    whichever one happened to be served first — which makes
    ``matched_queries`` in the dossier and in ``final_evidence.json`` say the
    wrong thing about how a passage was reached.

    Labels are assigned here and nowhere afterwards. That is what makes
    ``evidence_refs: [E12]`` in the frontmatter name one specific passage in the
    dossier: a metadata scope of its own, exactly as each report section has one.
    """
    attribution: dict[str, list[str]] = {}
    for _, run in runs:
        for item in run.evidence:
            bucket = attribution.setdefault(item.key, [])
            for query in item.matched_queries:
                if query not in bucket:
                    bucket.append(query)

    cursors = {objective: 0 for objective, _ in runs}
    chosen: dict[str, Evidence] = {}
    progressed = True
    while progressed and len(chosen) < limit:
        progressed = False
        for objective, run in runs:
            if len(chosen) >= limit:
                break
            position = cursors[objective]
            while position < len(run.evidence):
                candidate = run.evidence[position]
                position += 1
                if candidate.key not in chosen:
                    chosen[candidate.key] = candidate
                    progressed = True
                    break
            cursors[objective] = position

    selected = list(chosen.values())
    for position, item in enumerate(selected, start=1):
        item.label = f"E{position}"
        item.matched_queries = attribution.get(item.key, item.matched_queries)
    return selected


def evidence_for(run: RetrievalRun, evidence: Sequence[Evidence], limit: int) -> list[Evidence]:
    """The share of the metadata evidence set one pass is shown.

    What this objective's own retrieval selected, in its own ranked order, mapped
    onto the shared labels. A pass reads what it searched for rather than a slice
    of everything, and the labels still come from the union, so an item cited by
    two passes is the same ``E12`` in both.
    """
    by_key = {item.key: item for item in evidence}
    window = [by_key[item.key] for item in run.evidence if item.key in by_key]
    # An objective whose selection fell entirely outside the union reads the
    # whole set rather than an empty prompt.
    return (window or list(evidence))[:limit]


class MetadataExtractor:
    """Retrieve for, extract, and ground the structured metadata of one compound."""

    def __init__(
        self,
        llm: LocalLLM,
        config: Config,
        *,
        retriever: Any = None,
        debug: DebugWriter | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self.llm = llm
        self.config = config
        self.retriever = retriever
        self.debug = debug
        self.log = log
        self.model = str(config.get("generation.metadata_model"))
        self._policy: MetadataPolicy | None = None
        self._catalog_names: list[str] | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.config.get("metadata.enabled", True)) and self.retriever is not None

    @property
    def seed(self) -> int | None:
        """Sampling seed for every pass, beside the writer's and the organizer's.

        The last stage that varied between runs of an identical configuration,
        and it varies by more than the other two did. Measured on one compound
        over two runs an hour apart, same corpus, same queries, same evidence:
        nine grounded doses and three routes on one, three doses and no routes on
        the other. Nothing was wrong in either -- every entry in both was
        grounded -- but a stage whose output moves that far cannot be compared
        against itself, and a report is not reproducible while it does.
        """
        value = self.config.get("generation.metadata_seed")
        return None if value is None else int(value)

    @property
    def policy(self) -> MetadataPolicy:
        """Spelling and vocabulary policy, read once per run."""
        if self._policy is None:
            self._policy = load_policy(
                self.config.resolve("metadata.objectives_file", "config/metadata_objectives.yaml")
            )
        return self._policy

    @property
    def catalog_names(self) -> list[str]:
        """Every compound name and alias the catalog records, longest first.

        The vocabulary behind the compound-locality check on routes and forms:
        what counts as "some other substance" in a span is a substance this
        repository already has a record of, not a word that looked like one.
        Longest first so "testosterone enanthate" is reported rather than
        "testosterone" when a span writes both.

        A missing catalog yields an empty list and the check does not run. That
        is the opposite of ``load_policy``'s failure mode, and deliberately: this
        list only ever *removes* items, so an empty one means nothing is refused
        rather than nothing is accepted.
        """
        if self._catalog_names is None:
            path = self.config.resolve("corpus.catalog_dir", "catalog") / "compounds.json"
            names: list[str] = []
            try:
                records = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                records = []
            for record in records if isinstance(records, list) else []:
                if not isinstance(record, dict):
                    continue
                for name in [record.get("name"), *(record.get("aliases") or [])]:
                    text = " ".join(str(name or "").split())
                    if text:
                        names.append(text)
            self._catalog_names = sorted(set(names), key=len, reverse=True)
        return self._catalog_names

    def foreign_names(self, compound_terms: Sequence[str]) -> list[str]:
        """Catalog names that are not names of the compound being reported on.

        Filtered by ``names_compound`` rather than by string equality, so
        "Trenbolone Acetate" is recognised as this compound on a trenbolone
        report and does not become a reason to refuse its own routes.
        """
        ester_ids = self.policy.ester_vocabulary
        return [
            name
            for name in self.catalog_names
            if not names_compound(name, compound_terms, ester_ids)
        ]

    def substance_vocabulary(
        self, compound_terms: Sequence[str], evidence: Sequence[Evidence]
    ) -> list[str]:
        """Every substance name the locality check may refuse a span for.

        The compound catalog, plus the entity labels on whatever atomic facts
        this stage retrieved. The catalog is the authority and the entities are
        the supplement: they name the research chemicals, the brands spelled
        another way and the ordinary drugs the catalog has no record of, which is
        the gap the clause-level check could not see.
        """
        names = self.foreign_names(compound_terms)
        if not self.config.get("metadata.locality.use_fact_entities", True):
            return names
        known = {name.casefold() for name in names}
        extra = substance_entities(
            evidence,
            policy=self.policy,
            compound_terms=compound_terms,
            catalog_names=names,
            min_sources=int(
                self.config.get("metadata.locality.min_sources_for_entity", 2)
            ),
        )
        names.extend(name for name in extra if name.casefold() not in known)
        return sorted(set(names), key=len, reverse=True)

    # -- retrieval ---------------------------------------------------------
    @property
    def objectives(self) -> list[Objective]:
        """Everything this stage searches for, in the order it searches.

        The configured objectives first, then one per risk domain. The domains
        are objectives like any other -- same retriever, same limit, same union,
        same labels -- because the alternative is a second retrieval path that
        would have to be kept honest separately.
        """
        objectives = list(self.policy.objectives)
        if self.config.get("metadata.risk_domains.enabled", True):
            objectives.extend(risk_objectives(self.policy))
        return objectives

    def retrieve(
        self, *, drug: str, aliases: Sequence[str]
    ) -> tuple[list[Evidence], list[tuple[Objective, list[str], RetrievalRun]]]:
        query_limit = int(self.config.get("metadata.max_queries_per_objective", 40))
        retrieval_limit = int(self.config.get("metadata.retrieval_limit", 60))
        evidence_limit = int(self.config.get("metadata.evidence_limit", 180))

        graph_enabled = bool(self.config.get("metadata.risk_domains.graph.enabled", True))
        passes: list[tuple[Objective, list[str], RetrievalRun]] = []
        for objective in self.objectives:
            queries = expand_queries(objective, drug, aliases, query_limit)
            if not queries:
                continue
            # A domain pass may also be offered facts the evidence graph has
            # already linked to this compound and this domain. The retriever
            # owns what that does to the ranking; this only names the domain.
            domain = domain_of(objective.id) if graph_enabled else ""
            run = self.retriever.retrieve(
                queries, aliases=aliases, limit=retrieval_limit, graph_domain=domain
            )
            passes.append((objective, queries, run))
        evidence = merge_objective_runs(
            [(objective.id, run) for objective, _, run in passes], evidence_limit
        )
        return evidence, passes

    def _schema_for(self, objective_id: str) -> dict[str, Any]:
        """The grammar for one objective, with `marker` closed over the live
        policy for the two objectives that carry it.
        """
        if objective_id in _MARKER_OBJECTIVES:
            markers = list(self.policy.markers)
            if objective_id == "pharmacology":
                return pharmacology_schema(markers)
            return lab_interference_schema(markers)
        return SCHEMAS[objective_id]

    # -- per-pass budgets --------------------------------------------------
    #
    # A risk domain reads a narrower window than an identity or a dosing pass,
    # and the asymmetry is deliberate. Those two are the recall-critical passes:
    # an ester or a dose that is never retrieved cannot be recovered by any later
    # stage, which is what `metadata.retrieval_limit: 60` and a 45-item window
    # are for. A domain pass asks a yes/no question of a vocabulary it was handed
    # -- "does the evidence support any of these sixteen cardiovascular concerns"
    # -- and on a measured run each of the sixteen found between 0 and 5 usable
    # items in its 45. The rest was prefill nobody read, sixteen times per
    # compound.
    @property
    def domain_evidence_limit(self) -> int:
        return int(
            self.config.get(
                "metadata.risk_domains.pass_evidence_limit",
                self.config.get("metadata.pass_evidence_limit", 45),
            )
        )

    @property
    def domain_hydration(self) -> tuple[int, int]:
        """Characters of neighbouring source text a domain pass renders.

        Separate from `metadata.hydration.*` because the two answer different
        questions of a passage. Hydration exists because a *figure* often sits
        beside the retrieved sentence rather than inside it -- the ester
        half-lives case that motivated the feature. A domain concern is normally
        written in the passage itself, so a domain pass buys less with the same
        characters.
        """
        return (
            int(
                self.config.get(
                    "metadata.risk_domains.hydration.context_chars",
                    self.config.get("metadata.hydration.context_chars", 250),
                )
            ),
            int(
                self.config.get(
                    "metadata.risk_domains.hydration.context_budget",
                    self.config.get("metadata.hydration.context_budget", 12000),
                )
            ),
        )

    # -- extraction --------------------------------------------------------
    def _common(
        self,
        drug: str,
        evidence: Sequence[Evidence],
        *,
        hydration: tuple[int, int] | None = None,
    ) -> str:
        context_chars, context_budget = hydration or (
            int(self.config.get("metadata.hydration.context_chars", 250)),
            int(self.config.get("metadata.hydration.context_budget", 12000)),
        )
        return COMMON_RULES.format(
            drug=drug,
            evidence=format_evidence(
                evidence,
                excerpt_chars=int(self.config.get("generation.evidence_excerpt_chars", 900)),
                context_chars=context_chars,
                context_budget=context_budget,
            ),
        )

    def _structured(
        self, prompt: str, schema: dict[str, Any], *, role: str = "metadata"
    ) -> dict[str, Any]:
        return self.llm.structured(
            self.model,
            prompt,
            schema,
            system=METADATA_SYSTEM,
            temperature=float(self.config.get("generation.metadata_temperature", 0.1)),
            num_predict=int(self.config.get("generation.metadata_num_predict", 3000)),
            seed=self.seed,
            default={},
            role=role,
        )

    def _call(self, objective_id: str, drug: str, evidence: Sequence[Evidence]) -> dict[str, Any]:
        prompt = PROMPTS[objective_id].format(drug=drug, common=self._common(drug, evidence))
        return self._structured(prompt, self._schema_for(objective_id))

    def _call_domain(
        self, spec: RiskDomainPolicy, drug: str, evidence: Sequence[Evidence]
    ) -> dict[str, Any]:
        """One structured call about one risk domain."""
        concerns = list(spec.concerns)
        prompt = RISK_DOMAIN_PROMPT.format(
            drug=drug,
            domain_label=spec.domain.replace("_", " "),
            concerns="\n".join(f"- {concern}" for concern in concerns),
            common=self._common(drug, evidence, hydration=self.domain_hydration),
        )
        return self._structured(
            prompt, risk_domain_schema(concerns), role="metadata_risk_domain"
        )

    # -- repair --------------------------------------------------------
    @property
    def repair_enabled(self) -> bool:
        return bool(self.config.get("metadata.repair.enabled", True))

    @property
    def repair_max_items(self) -> int:
        return max(0, int(self.config.get("metadata.repair.max_items", 8)))

    def _repair(
        self,
        objective_id: str,
        drug: str,
        evidence: Sequence[Evidence],
        rejected: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """One re-ask over the same objective, told what was refused and why.

        Returns ``{}`` when there is nothing to repair with -- disabled, no
        rejections from this pass, or none carrying a `value` worth showing
        back to the model -- so a caller can treat an empty result the same
        way an unrepaired pass with nothing wrong would be treated.
        """
        if not self.repair_enabled or not rejected:
            return {}
        addendum = REPAIR_ADDENDUM.format(
            rejected=_format_rejected(rejected, limit=self.repair_max_items)
        )
        prompt = (
            f"{PROMPTS[objective_id].format(drug=drug, common=self._common(drug, evidence))}"
            f"\n\n{addendum}"
        )
        return self._structured(prompt, self._schema_for(objective_id))

    def _repair_domain(
        self,
        spec: RiskDomainPolicy,
        drug: str,
        evidence: Sequence[Evidence],
        rejected: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        if not self.repair_enabled or not rejected:
            return {}
        concerns = list(spec.concerns)
        addendum = REPAIR_ADDENDUM.format(
            rejected=_format_rejected(rejected, limit=self.repair_max_items)
        )
        base_prompt = RISK_DOMAIN_PROMPT.format(
            drug=drug,
            domain_label=spec.domain.replace("_", " "),
            concerns="\n".join(f"- {concern}" for concern in concerns),
            common=self._common(drug, evidence, hydration=self.domain_hydration),
        )
        return self._structured(
            f"{base_prompt}\n\n{addendum}",
            risk_domain_schema(concerns),
            role="metadata_risk_domain",
        )

    def _read_with_repair(
        self,
        metadata: StructuredMetadata,
        reader: Callable[[Mapping[str, Any]], None],
        result: Mapping[str, Any],
        repair_call: Callable[[Sequence[Mapping[str, Any]]], dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Read a pass's result, and if it left new rejections behind, spend
        one repair call on them and read that too.

        Reading the repair result the same way the first pass would have is
        what makes this safe to call unconditionally: a repair call that
        finds nothing new just adds nothing, through the same grounding every
        other item in this stage goes through. Nothing here trusts the repair
        pass more than the first one.
        """
        before_rejected = len(metadata.rejected)
        reader(result)
        new_rejections = metadata.rejected[before_rejected:]
        if not new_rejections:
            return None
        repair_result = repair_call(new_rejections)
        if not repair_result:
            return None
        before_items = metadata.item_count
        reader(repair_result)
        metadata.repaired += metadata.item_count - before_items
        return repair_result

    def extract(
        self, *, drug: str, aliases: Sequence[str] = (), slug: str = ""
    ) -> StructuredMetadata:
        """Run the whole stage for one compound.

        Returns a fully-formed ``StructuredMetadata`` in every case, including
        one with nothing in it. A compound the corpus supports no metadata for
        gets empty arrays, which is the honest answer and is what the frontmatter
        renders.
        """
        metadata = StructuredMetadata(model=self.model)
        if not self.enabled:
            return metadata

        alias_list = [drug, *[alias for alias in aliases if alias and alias.lower() != drug.lower()]]
        evidence, passes = self.retrieve(drug=drug, aliases=alias_list)
        metadata.evidence = [item.provenance() for item in evidence]
        if not evidence:
            self._write_debug(slug or drug, metadata, passes, {})
            return metadata

        by_label = {item.label: item for item in evidence}
        pass_limit = int(self.config.get("metadata.pass_evidence_limit", 45))
        parent_terms = [*alias_list, drug.lower()]
        foreign = self.substance_vocabulary(alias_list, evidence)
        source_count = _source_counter(evidence)
        raw_outputs: dict[str, Any] = {}

        # One reader per non-domain objective, closing over everything that
        # does not change between the first pass and a repair pass -- so the
        # repair pass is read exactly the way the first pass would have been.
        readers: dict[str, Callable[[Mapping[str, Any]], None]] = {
            "identity": lambda result: self._read_identity(
                result,
                by_label,
                metadata,
                parent_terms=parent_terms,
                compound_terms=alias_list,
                foreign_names=foreign,
                source_count=source_count,
            ),
            "dosing": lambda result: self._read_dosing(
                result, by_label, metadata, compound_terms=alias_list, foreign_names=foreign
            ),
            "pharmacology": lambda result: self._read_pharmacology(result, by_label, metadata),
            "lab_interference": lambda result: self._read_lab_interferences(
                result, by_label, metadata
            ),
        }

        for objective, queries, run in passes:
            domain = domain_of(objective.id)
            if domain:
                # A domain pass answers for itself and records that it ran,
                # whatever it found. "Searched and empty" and "never explored"
                # are different statements and the field's whole invariant is
                # the difference between them.
                spec = self.policy.risk_domains[domain]
                window = evidence_for(run, evidence, self.domain_evidence_limit)
                result = self._call_domain(spec, drug, window)
                raw_outputs[objective.id] = result
                repair_result = self._read_with_repair(
                    metadata,
                    lambda result: self._read_risk_domain(
                        domain,
                        result,
                        by_label,
                        metadata,
                        retrieved=len(run.evidence),
                        compound_terms=alias_list,
                        foreign_names=foreign,
                    ),
                    result,
                    lambda rejected: self._repair_domain(spec, drug, window, rejected),
                )
                if repair_result:
                    raw_outputs[f"{objective.id}:repair"] = repair_result
                continue
            if objective.id not in PROMPTS:
                continue
            window = evidence_for(run, evidence, pass_limit)
            result = self._call(objective.id, drug, window)
            raw_outputs[objective.id] = result
            reader = readers.get(objective.id)
            if reader is not None:
                repair_result = self._read_with_repair(
                    metadata,
                    reader,
                    result,
                    lambda rejected: self._repair(objective.id, drug, window, rejected),
                )
                if repair_result:
                    raw_outputs[f"{objective.id}:repair"] = repair_result

        metadata.objectives = [
            {
                "id": objective.id,
                "description": objective.description,
                "queries": queries,
                "candidates": run.candidates_before_truncation,
                "retrieved": len(run.evidence),
            }
            for objective, queries, run in passes
        ]
        self._write_debug(slug or drug, metadata, passes, raw_outputs, foreign)
        return metadata

    # -- per-pass readers --------------------------------------------------
    def _read_identity(
        self,
        result: Mapping[str, Any],
        by_label: Mapping[str, Evidence],
        metadata: StructuredMetadata,
        *,
        parent_terms: Sequence[str],
        compound_terms: Sequence[str],
        foreign_names: Sequence[str],
        source_count: Callable[[str], int],
    ) -> None:
        minimum = int(self.config.get("metadata.esters.min_sources_for_unlisted", 2))
        for raw in entries(result, "esters"):
            ester, rejection = validate_ester(
                raw,
                by_label,
                policy=self.policy,
                parent_terms=parent_terms,
                source_count=source_count,
                min_sources_for_unlisted=minimum,
            )
            if rejection is not None:
                metadata.rejected.append(rejection)
            if ester is not None:
                metadata.esters.append(ester)
        metadata.esters = merge_esters(metadata.esters)

        # `drug_classes` is read here rather than in a pass of its own: the
        # identity objective already retrieves the passages that define a
        # compound, and a fourth model call to re-read them buys nothing. Its
        # locality bar is the strict one -- see `validate_term`.
        for field, vocabulary, noun, strict in (
            ("routes", self.policy.routes, "route", False),
            ("forms", self.policy.forms, "form", False),
            ("drug_classes", self.policy.drug_classes, "drug_class", True),
        ):
            # Seeded from the current value -- see the comment in
            # `_read_dosing`. `routes` in particular is also appended to
            # below, from dosing entries, so an empty start here would lose
            # those too on a repair call.
            accepted: list[Term] = list(getattr(metadata, field))
            for raw in entries(result, field):
                terms, rejection = validate_term(
                    raw,
                    by_label,
                    field=field,
                    vocabulary=vocabulary,
                    compound_terms=compound_terms,
                    foreign_names=foreign_names,
                    ester_ids=self.policy.ester_vocabulary,
                    noun=noun,
                    require_compound_named=strict,
                )
                if rejection is not None:
                    metadata.rejected.append(rejection)
                accepted.extend(terms or [])
            setattr(metadata, field, merge_entries(accepted))

        raw_primary = result.get("primary_formulation")
        if isinstance(raw_primary, dict):
            known = {ester.id for ester in metadata.esters}
            ester, rejection = validate_ester(
                {**raw_primary, "name": raw_primary.get("ester")},
                by_label,
                policy=self.policy,
                parent_terms=parent_terms,
                source_count=source_count,
                min_sources_for_unlisted=minimum,
            )
            if ester is not None and ester.id in known:
                # Only ever a pointer into `esters`. A primary formulation naming
                # an ester the corpus did not support would assert by the back
                # door what the ester gate just refused.
                metadata.primary_formulation = {"ester": ester.id}
            elif rejection is not None:
                metadata.rejected.append({**rejection, "field": "primary_formulation"})

    def _read_dosing(
        self,
        result: Mapping[str, Any],
        by_label: Mapping[str, Evidence],
        metadata: StructuredMetadata,
        *,
        compound_terms: Sequence[str] = (),
        foreign_names: Sequence[str] = (),
    ) -> None:
        known = {ester.id: ester.name for ester in metadata.esters}
        chars = int(self.config.get("metadata.dosing.reported_text_chars", 240))
        overlap = float(self.config.get("generation.claims.min_term_overlap", 0.25))
        # Seeded from what is already there, not started empty: a repair call
        # answers for the same objective a second time, and this field is
        # read twice in that case (see `_read_with_repair`). Starting empty
        # would let a repair response that does not re-list an already-good
        # dose silently erase it -- `merge_entries` dedupes on identity, so
        # accumulating across both calls costs nothing when they agree.
        accepted = list(metadata.reported_dosing)
        for raw in entries(result, "reported_dosing"):
            report, rejection = validate_dose(
                raw,
                by_label,
                policy=self.policy,
                known_esters=known,
                compound_terms=compound_terms,
                foreign_names=foreign_names,
                reported_text_chars=chars,
                min_term_overlap=overlap,
            )
            if rejection is not None:
                metadata.rejected.append(rejection)
            if report is not None:
                accepted.append(report)
        limit = int(self.config.get("metadata.dosing.max_entries", 24))
        metadata.reported_dosing = merge_entries(accepted)[:limit]

        # A route the corpus states while stating a dose is a route the corpus
        # states. The identity pass reads identity and formulation passages, and
        # "intramuscularly or subcutaneously weekly" lives in a dosing passage --
        # so on the first trenbolone run every dose named a route and the report
        # published `routes: []`. Each of these is already grounded against the
        # evidence its own entry cites; this only stops that grounding being
        # thrown away for having been found by the wrong objective.
        known = {term.id for term in metadata.routes}
        for entry in metadata.reported_dosing:
            for route in entry.routes:
                if route not in known:
                    known.add(route)
                    metadata.routes.append(Term(id=route, grounding=entry.grounding))

    def _read_pharmacology(
        self,
        result: Mapping[str, Any],
        by_label: Mapping[str, Evidence],
        metadata: StructuredMetadata,
    ) -> None:
        known = {ester.id: ester.name for ester in metadata.esters}
        # Seeded from the current value -- see the comment in `_read_dosing`.
        values = list(metadata.pharmacokinetics)
        for raw in entries(result, "pharmacokinetics"):
            value, rejection = validate_pk(
                raw, by_label, policy=self.policy, known_esters=known
            )
            if rejection is not None:
                metadata.rejected.append(rejection)
            if value is not None:
                values.append(value)
        metadata.pharmacokinetics = merge_entries(values)

        markers = list(metadata.monitoring)
        for raw in entries(result, "monitoring"):
            found, rejection = validate_marker(raw, by_label, policy=self.policy)
            if rejection is not None:
                metadata.rejected.append(rejection)
            markers.extend(found or [])
        metadata.monitoring = merge_entries(markers)

    def _read_risk_domain(
        self,
        domain: str,
        result: Mapping[str, Any],
        by_label: Mapping[str, Evidence],
        metadata: StructuredMetadata,
        *,
        retrieved: int,
        compound_terms: Sequence[str] = (),
        foreign_names: Sequence[str] = (),
    ) -> None:
        """Ground one domain's concerns, and record that the domain was searched.

        The concerns go through ``validate_term`` beside routes and forms: in the
        vocabulary, in the cited evidence, and not attributed by the span to some
        other compound. The locality bar is the loose one rather than the strict
        one `drug_classes` uses, for the same reason a route gets the loose bar --
        a passage about this compound saying "blood pressure went through the
        roof" is about this compound, and demanding the name in the span would
        throw away most of what the corpus actually writes.
        """
        spec = self.policy.risk_domains[domain]
        # A repair call reads this domain a second time. `risk_domains` holds
        # one `RiskDomain` per domain and `domain_coverage` one record per
        # domain -- appending unconditionally, as a single-pass design could,
        # would leave two `RiskDomain(domain=domain, ...)` entries for the
        # same domain and two coverage records violating its own documented
        # "one record per domain" invariant. Found and merged into instead.
        existing = next((rd for rd in metadata.risk_domains if rd.domain == domain), None)
        accepted: list[Term] = list(existing.concerns) if existing is not None else []
        for raw in entries(result, "concerns"):
            terms, rejection = validate_term(
                raw,
                by_label,
                field=f"risk_domains.{domain}",
                vocabulary=spec.concerns,
                compound_terms=compound_terms,
                foreign_names=foreign_names,
                ester_ids=self.policy.ester_vocabulary,
                noun="concern",
            )
            if rejection is not None:
                metadata.rejected.append(rejection)
            accepted.extend(terms or [])
        concerns = merge_entries(accepted)
        if existing is not None:
            existing.concerns = concerns
        elif concerns:
            metadata.risk_domains.append(RiskDomain(domain=domain, concerns=concerns))
        coverage = next(
            (record for record in metadata.domain_coverage if record.get("domain") == domain),
            None,
        )
        updated_coverage = {
            "domain": domain,
            "searched": True,
            "queries": len(spec.queries),
            "retrieved": retrieved,
            "evidence_found": len(concerns),
            "emitted": bool(concerns),
        }
        if coverage is not None:
            coverage.update(updated_coverage)
        else:
            metadata.domain_coverage.append(updated_coverage)

    def _read_lab_interferences(
        self,
        result: Mapping[str, Any],
        by_label: Mapping[str, Evidence],
        metadata: StructuredMetadata,
    ) -> None:
        # Seeded from the current value -- see the comment in `_read_dosing`.
        entries_found = list(metadata.lab_interferences)
        for raw in entries(result, "lab_interferences"):
            item, rejection = validate_lab_interference(raw, by_label, policy=self.policy)
            if rejection is not None:
                metadata.rejected.append(rejection)
            if item is not None:
                entries_found.append(item)
        metadata.lab_interferences = merge_entries(entries_found)

    # -- artifacts ---------------------------------------------------------
    def _write_debug(
        self,
        key: str,
        metadata: StructuredMetadata,
        passes: Sequence[tuple[Objective, list[str], RetrievalRun]],
        raw_outputs: Mapping[str, Any],
        foreign_names: Sequence[str] = (),
    ) -> None:
        """Enough to tell four different failures apart.

        Was it never retrieved (`retrieval_results`), retrieved and ignored by
        the extractor (`final_evidence` against `metadata_raw`), emitted and
        refused by grounding (`metadata_rejected`), or rendered
        (`metadata_grounded`)? Without all four, "the report has no enanthate" is
        a question nobody can answer.
        """
        if self.debug is None or not self.debug.enabled:
            return
        write = self.debug.write_json
        write(key, DEBUG_SECTION, "retrieval_plan", {
            "objectives": [
                {"id": objective.id, "description": objective.description, "queries": queries}
                for objective, queries, _ in passes
            ]
        })
        write(key, DEBUG_SECTION, "retrieval_results", {
            objective.id: run.as_dict() for objective, _, run in passes
        })
        write(key, DEBUG_SECTION, "final_evidence", {"evidence": metadata.evidence})
        write(key, DEBUG_SECTION, "metadata_raw", dict(raw_outputs))
        write(key, DEBUG_SECTION, "metadata_grounded", metadata.fields())
        write(key, DEBUG_SECTION, "metadata_rejected", {"rejected": metadata.rejected})
        # The searched-and-empty record, in its own artifact because it answers a
        # question the other five cannot: was this domain explored at all? A
        # frontmatter with no `renal` entry and a coverage record saying renal was
        # searched over 41 passages and grounded nothing is a report that looked;
        # without this artifact the two are the same empty list.
        write(
            key,
            DEBUG_SECTION,
            "risk_domain_coverage",
            {"domains": metadata.domain_coverage},
        )
        # What "a different compound" meant on this run. The catalog half is
        # stable and reviewable; the fact-entity half grows with extraction, and
        # a refusal that reads oddly is answered by looking at this list rather
        # than by guessing at what was in it.
        write(key, DEBUG_SECTION, "substance_vocabulary", {"names": list(foreign_names)})


def _items(value: Any) -> list[Mapping[str, Any]]:
    """Entries from a field that should be a list of objects.

    A single object is read as a list of one. Models answer that way when a
    compound has exactly one of something, and discarding it for arriving
    unwrapped throws away a real answer over punctuation.
    """
    if isinstance(value, Mapping):
        return [value]
    return [item for item in value or [] if isinstance(item, Mapping)]


def entries(result: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
    """The named list, or the response itself if it *is* one of the entries.

    Asked for `{"reported_dosing": [...]}` a model sometimes answers with a bare
    dose object, having filled in the item rather than the envelope. That is a
    real extraction with the wrapper missing, and reading it costs one key check
    where discarding it costs the entire pass -- which it did once, silently.
    """
    if key in result:
        return _items(result.get(key))
    if result and not any(name in result for name in SCHEMA_KEYS):
        return _items(result)
    return []


def _source_counter(evidence: Sequence[Evidence]) -> Callable[[str], int]:
    """How many distinct sources write a given term anywhere in this evidence.

    The measure behind the ester promotion rule. Distinct *sources*, not
    passages: one long transcript repeating a mis-heard name six times is still
    one source having heard it wrong once.
    """

    def count(term: str) -> int:
        sources = {
            item.source_id
            for item in evidence
            if item.source_id and term_in(term, item.text)
        }
        return len(sources)

    return count

"""Content organization.

Retrieval returns a pile of passages ordered by fusion score. That order is a
retrieval artefact, not a structure a reader can follow. The organizer decides
what the section is actually made of: which concepts are present, what order
they belong in, which passages support each one, what is redundant, and what
belongs in a different section.

Subsections are derived per compound rather than templated. A compound whose
corpus coverage is all mechanism gets mechanism subsections; one whose coverage
is all reported practice gets different ones. Only the top-level section
headings are fixed.

It also decides which *facts* have to survive being written up. Structure alone
is not enough: a passage can be assigned to exactly the right subsection and
still lose the figure it was assigned for, because a writer handed forty-five
passages has no way to tell that `Active life: 2-3 days` is the reason one of
them is there. `key_details` is the organizer saying so explicitly, and every
one of them is checked against the evidence before it reaches the writer --
see :mod:`dmm.generation.grounding`. The organizer may paraphrase; it may not
supply a fact the corpus does not have.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from dmm.config import SectionSpec
from dmm.generation.grounding import DEFAULT_TERM_OVERLAP, KeyDetail, validate_details
from dmm.generation.prompts import (
    ASSIGNED,
    BELONGS_ELSEWHERE,
    DISPOSITION_ORDER,
    IRRELEVANT,
    PED_CONTEXT_GUARD,
    RESERVE,
    format_evidence,
)
from dmm.models.ollama_client import LocalLLM
from dmm.retrieval.hybrid_retriever import Evidence

_ID_ARRAY = {"type": "array", "items": {"type": "string"}}

OUTLINE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "subsections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "focus": {"type": "string"},
                    "evidence_ids": _ID_ARRAY,
                    "key_details": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "detail": {"type": "string"},
                                "evidence_ids": _ID_ARRAY,
                                "supporting_spans": _ID_ARRAY,
                            },
                            "required": ["detail", "evidence_ids", "supporting_spans"],
                        },
                    },
                },
                "required": ["title", "focus", "evidence_ids"],
            },
        },
        "evidence_dispositions": {
            "type": "object",
            "properties": {
                "reserve": _ID_ARRAY,
                "belongs_elsewhere": _ID_ARRAY,
                "irrelevant": _ID_ARRAY,
            },
        },
        "belongs_elsewhere": _ID_ARRAY,
        "tensions": _ID_ARRAY,
        "coverage_note": {"type": "string"},
    },
    "required": ["subsections"],
}

ORGANIZER_SYSTEM = (
    "You organize retrieved evidence into a section outline. You decide structure "
    "and assignment, and you name the specific facts that must survive being "
    "written up. You do not write prose and you do not add facts of your own."
)

ORGANIZER_PROMPT = """Organize the evidence below into an outline for one section of a report about {drug}.

SECTION: {heading}

SECTION OBJECTIVE:
{objective}

OTHER SECTIONS IN THIS REPORT (material belonging to one of these should not be organized here):
{other_sections}

{already_covered}Decide:

1. `subsections`: the natural structure of what the evidence actually contains. Order them so each \
one builds on the last — for a mechanism, follow the causal chain from molecular interaction to \
whole-body effect. Give each a specific title naming its content, not a generic label. Two to six \
subsections is typical; use one if the evidence is thin, more if it is genuinely varied. Do not \
invent a subsection the evidence cannot fill.

Retrieval returns overlapping evidence for every section, so the same strong material will keep \
reappearing. Do NOT recreate a subsection that an earlier section has already covered. If this \
section's evidence is dominated by a topic already written elsewhere, either find the angle that is \
genuinely specific to THIS section's objective, or leave that topic out and put it in \
`belongs_elsewhere`. A section that restates a previous section adds nothing.

2. `focus`: for each subsection, one sentence saying what it must explain and, where the evidence \
supports it, why that matters to the reader described below.

3. `evidence_ids`: every evidence item that belongs in that subsection. An item may appear in more \
than one subsection only when it genuinely supports both. Assign each item to its best home.

4. `key_details`: for each subsection, the specific facts that the written section would be wrong \
or useless without. A key detail is normally a quantitative value, a range, a unit, a ratio, a \
duration, a named entity, or a mechanistic distinction — the kind of thing a writer summarising \
forty passages will smooth into a vague phrase unless told not to. At most {max_details} per \
subsection, and fewer is normal: this is a short list of things that must survive, not an index of \
every number in the evidence.

Choose them from the SECTION OBJECTIVE above, not from whatever the evidence is most enthusiastic \
about. Take each property the objective names in turn and ask whether the evidence gives a specific \
answer for it. Where it does, that answer is the first thing to promote — an objective that names \
half-life means a half-life figure in the evidence outranks anything else that subsection could \
carry. Where the evidence answers a property only in general terms, promote nothing for it and \
record the shortfall in `coverage_note`. And where the evidence gives both a figure and a \
description of the figure, promote the figure: "2-3 days" survives being written up and "a short \
active life" does not.

Each key detail has three parts:
- `detail`: one sentence stating the fact, in your own words if you prefer.
- `evidence_ids`: the item or items it comes from.
- `supporting_spans`: short phrases COPIED from those items, word for word, that say it.

The spans are checked against the evidence automatically. A key detail whose spans are not found, \
or whose numbers are not in the evidence, or whose wording goes further than the evidence does, is \
discarded. So do not promote a detail you cannot quote: if the evidence says "repeated \
administration causes accumulation", the detail says that, not "steady state is reached over a \
cycle". Copy the span; do not reconstruct it from memory. The audience document below is not \
evidence and can never support a key detail.

5. `evidence_dispositions`: what to do with every item you did not assign to a subsection. Sort \
them into exactly one of:
- `reserve`: relevant to this section, but the structure above did not need it.
- `belongs_elsewhere`: real material that belongs in a different section of this report.
- `irrelevant`: off-topic here, duplicates another item, or too vague to use.
An item you leave out of all three is treated as `reserve`.

6. `belongs_elsewhere`: topics present in the evidence that should be written in a different \
section of this report. Name the topic and the section.

7. `tensions`: trade-offs, disagreements between sources, or effects that pull against each other \
and should be explained rather than smoothed over.

8. `coverage_note`: what the evidence does NOT cover that this section's objective asks for. Be \
specific; this is recorded, not written into the report.

Use only the evidence IDs listed. Do not add facts, do not summarize, do not write prose.

Some items are shown with NEARBY CONTEXT BEFORE and NEARBY CONTEXT AFTER. That is the source text \
immediately around the retrieved passage, from the same document. You may assign and quote from it \
exactly as you would the passage itself.

{ped_guard}

READER CONTEXT:
{ped_context}

EVIDENCE:
{evidence}

Return JSON with keys: subsections, evidence_dispositions, belongs_elsewhere, tensions, coverage_note."""


@dataclass
class Subsection:
    title: str
    focus: str
    evidence_ids: list[str] = field(default_factory=list)
    key_details: list[KeyDetail] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "focus": self.focus,
            "evidence_ids": self.evidence_ids,
            "key_details": [detail.as_dict() for detail in self.key_details],
        }


@dataclass
class Outline:
    section_id: str
    subsections: list[Subsection] = field(default_factory=list)
    # label -> one of prompts.DISPOSITION_ORDER. Every item in the organizer's
    # window appears exactly once.
    evidence_dispositions: dict[str, str] = field(default_factory=dict)
    belongs_elsewhere: list[str] = field(default_factory=list)
    tensions: list[str] = field(default_factory=list)
    coverage_note: str = ""
    rejected_details: list[dict[str, Any]] = field(default_factory=list)
    model: str = ""
    fallback_reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "model": self.model,
            "fallback_reason": self.fallback_reason,
            "subsections": [item.as_dict() for item in self.subsections],
            "evidence_dispositions": {
                disposition: self.ids_with(disposition) for disposition in DISPOSITION_ORDER
            },
            # Derived, and kept so a dossier written before dispositions existed
            # still reads the same way: everything the organizer did not assign.
            "excluded_evidence_ids": [
                label
                for label, disposition in self.evidence_dispositions.items()
                if disposition != ASSIGNED
            ],
            "rejected_details": self.rejected_details,
            "belongs_elsewhere": self.belongs_elsewhere,
            "tensions": self.tensions,
            "coverage_note": self.coverage_note,
        }

    def used_evidence_ids(self) -> list[str]:
        seen: list[str] = []
        for subsection in self.subsections:
            for identifier in subsection.evidence_ids:
                if identifier not in seen:
                    seen.append(identifier)
        return seen

    def ids_with(self, disposition: str) -> list[str]:
        return [
            label
            for label, value in self.evidence_dispositions.items()
            if value == disposition
        ]

    def key_details(self) -> list[KeyDetail]:
        return [detail for subsection in self.subsections for detail in subsection.key_details]

    def planned_details(self) -> list[tuple[str, list[KeyDetail]]]:
        """Content commitments grouped by the subsection that promoted them."""
        return [
            (subsection.title, subsection.key_details)
            for subsection in self.subsections
            if subsection.key_details
        ]


def _string_list(value: Any, limit: int = 20) -> list[str]:
    if not isinstance(value, list):
        return []
    return [" ".join(str(item).split()) for item in value if str(item).strip()][:limit]


class ContentOrganizer:
    def __init__(self, llm: LocalLLM, config) -> None:
        self.llm = llm
        self.config = config
        self.model = str(config.get("generation.organizer_model"))

    @property
    def seed(self) -> int | None:
        """The organizer's sampling seed, beside the writer's.

        The plan is an output like any other: identical evidence and identical
        configuration should name the same details twice. Without this the stage
        promoted a given grounded detail on one run and not the next, which makes
        an organizer change impossible to tell from the stage varying on its own.
        """
        value = self.config.get("generation.organizer_seed")
        return None if value is None else int(value)

    def organize(
        self,
        *,
        drug: str,
        section: SectionSpec,
        evidence: Sequence[Evidence],
        other_sections: Sequence[str],
        ped_context: str,
        already_covered: Sequence[str] = (),
    ) -> Outline:
        limit = int(self.config.get("generation.organizer_evidence_limit", 45))
        window = list(evidence)[:limit]
        if not window:
            return Outline(
                section_id=section.id,
                model=self.model,
                fallback_reason="no evidence retrieved for this section",
            )

        max_details = int(self.config.get("generation.claims.max_per_subsection", 4))
        prompt = ORGANIZER_PROMPT.format(
            drug=drug,
            heading=section.heading,
            objective=section.objective,
            other_sections="\n".join(f"- {title}" for title in other_sections) or "(none)",
            already_covered=(
                "SUBSECTIONS ALREADY WRITTEN IN EARLIER SECTIONS, one per line as "
                "`section — title`. Do not reuse any of these titles, and do not "
                "propose a near-duplicate of one. Where this section genuinely has "
                "more to say on the same topic, title the subsection for what is "
                "new here rather than for the topic:\n"
                + "\n".join(f"- {item}" for item in already_covered)
                + "\n\n"
            )
            if already_covered
            else "",
            max_details=max_details,
            ped_guard=PED_CONTEXT_GUARD,
            ped_context=ped_context,
            evidence=format_evidence(
                window,
                excerpt_chars=int(self.config.get("generation.evidence_excerpt_chars", 900)),
                context_chars=int(
                    self.config.get("generation.hydration.organizer_context_chars", 250)
                ),
                context_budget=int(
                    self.config.get("generation.hydration.organizer_context_budget", 14000)
                ),
            ),
        )
        result = self.llm.structured(
            self.model,
            prompt,
            OUTLINE_SCHEMA,
            system=ORGANIZER_SYSTEM,
            temperature=float(self.config.get("generation.organizer_temperature", 0.2)),
            num_predict=int(self.config.get("generation.organizer_num_predict", 2000)),
            seed=self.seed,
            default={"subsections": []},
            role="organizer",
        )

        by_label = {item.label: item for item in window}
        valid_ids = set(by_label)
        overlap = float(
            self.config.get("generation.claims.min_term_overlap", DEFAULT_TERM_OVERLAP)
        )

        subsections: list[Subsection] = []
        rejected: list[dict[str, Any]] = []
        for entry in result.get("subsections") or []:
            if not isinstance(entry, dict):
                continue
            title = " ".join(str(entry.get("title", "")).split())
            if not title:
                continue
            ids = [
                identifier
                for identifier in _string_list(entry.get("evidence_ids"), limit=limit)
                if identifier in valid_ids
            ]
            details, dropped = validate_details(
                entry.get("key_details") or [],
                by_label,
                min_term_overlap=overlap,
                max_details=max_details,
            )
            rejected.extend(dropped)
            # A promoted detail carries its evidence with it: a subsection that
            # commits to a figure must hold the passage the figure came from,
            # whatever the organizer listed under `evidence_ids`.
            for detail in details:
                for identifier in detail.evidence_ids:
                    if identifier not in ids:
                        ids.append(identifier)
            subsections.append(
                Subsection(
                    title=title,
                    focus=" ".join(str(entry.get("focus", "")).split()),
                    evidence_ids=ids,
                    key_details=details,
                )
            )

        fallback = None
        if not subsections:
            # Structure failed, but the evidence is still good. Write the section
            # as a single block rather than dropping retrieved material.
            fallback = "organizer produced no usable subsections; using a single block"
            subsections = [
                Subsection(title="", focus=section.objective, evidence_ids=[item.label for item in window])
            ]

        return Outline(
            section_id=section.id,
            subsections=subsections,
            evidence_dispositions=_dispositions(result, subsections, window),
            belongs_elsewhere=_string_list(result.get("belongs_elsewhere")),
            tensions=_string_list(result.get("tensions")),
            coverage_note=" ".join(str(result.get("coverage_note", "")).split()),
            rejected_details=rejected,
            model=self.model,
            fallback_reason=fallback,
        )


def _dispositions(
    result: dict[str, Any], subsections: Sequence[Subsection], window: Sequence[Evidence]
) -> dict[str, str]:
    """Sort every item in the window into exactly one disposition.

    "Not assigned" and "not useful" used to be the same list, which made the
    organizer's advice unusable: the pipeline had to hand back everything it
    rejected, because among the rejections was the passage carrying the
    compound's active life. Separating them lets the writer be told what a
    passage is for without the organizer being able to delete it.
    """
    limit = len(window)
    raw = result.get("evidence_dispositions")
    raw = raw if isinstance(raw, dict) else {}
    proposed: dict[str, list[str]] = {
        RESERVE: _string_list(raw.get("reserve"), limit=limit),
        BELONGS_ELSEWHERE: _string_list(raw.get("belongs_elsewhere"), limit=limit),
        # A model that answers with the older key name is understood rather than
        # having its whole judgement discarded.
        IRRELEVANT: _string_list(raw.get("irrelevant"), limit=limit)
        or _string_list(result.get("excluded_evidence_ids"), limit=limit),
    }

    assigned = {
        identifier for subsection in subsections for identifier in subsection.evidence_ids
    }
    dispositions: dict[str, str] = {}
    for item in window:
        label = item.label
        if label in assigned:
            dispositions[label] = ASSIGNED
            continue
        for disposition in (IRRELEVANT, BELONGS_ELSEWHERE, RESERVE):
            if label in proposed[disposition]:
                dispositions[label] = disposition
                break
        else:
            # Silence is not rejection. An item the organizer never mentioned is
            # held in reserve, not thrown away.
            dispositions[label] = RESERVE
    return dispositions

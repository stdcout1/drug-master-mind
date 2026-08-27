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
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from dmm.config import SectionSpec
from dmm.generation.prompts import PED_CONTEXT_GUARD, format_evidence
from dmm.models.ollama_client import LocalLLM
from dmm.retrieval.hybrid_retriever import Evidence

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
                    "evidence_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "focus", "evidence_ids"],
            },
        },
        "excluded_evidence_ids": {"type": "array", "items": {"type": "string"}},
        "belongs_elsewhere": {"type": "array", "items": {"type": "string"}},
        "tensions": {"type": "array", "items": {"type": "string"}},
        "coverage_note": {"type": "string"},
    },
    "required": ["subsections"],
}

ORGANIZER_SYSTEM = (
    "You organize retrieved evidence into a section outline. You decide structure "
    "and assignment. You do not write prose and you do not add facts."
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

4. `excluded_evidence_ids`: items that are off-topic, duplicate another item's content, or too \
vague to use.

5. `belongs_elsewhere`: topics present in the evidence that should be written in a different \
section of this report. Name the topic and the section.

6. `tensions`: trade-offs, disagreements between sources, or effects that pull against each other \
and should be explained rather than smoothed over.

7. `coverage_note`: what the evidence does NOT cover that this section's objective asks for. Be \
specific; this is recorded, not written into the report.

Use only the evidence IDs listed. Do not add facts, do not summarize, do not write prose.

{ped_guard}

READER CONTEXT:
{ped_context}

EVIDENCE:
{evidence}

Return JSON with keys: subsections, excluded_evidence_ids, belongs_elsewhere, tensions, coverage_note."""


@dataclass
class Subsection:
    title: str
    focus: str
    evidence_ids: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"title": self.title, "focus": self.focus, "evidence_ids": self.evidence_ids}


@dataclass
class Outline:
    section_id: str
    subsections: list[Subsection] = field(default_factory=list)
    excluded_evidence_ids: list[str] = field(default_factory=list)
    belongs_elsewhere: list[str] = field(default_factory=list)
    tensions: list[str] = field(default_factory=list)
    coverage_note: str = ""
    model: str = ""
    fallback_reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "model": self.model,
            "fallback_reason": self.fallback_reason,
            "subsections": [item.as_dict() for item in self.subsections],
            "excluded_evidence_ids": self.excluded_evidence_ids,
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


def _string_list(value: Any, limit: int = 20) -> list[str]:
    if not isinstance(value, list):
        return []
    return [" ".join(str(item).split()) for item in value if str(item).strip()][:limit]


class ContentOrganizer:
    def __init__(self, llm: LocalLLM, config) -> None:
        self.llm = llm
        self.config = config
        self.model = str(config.get("generation.organizer_model"))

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

        prompt = ORGANIZER_PROMPT.format(
            drug=drug,
            heading=section.heading,
            objective=section.objective,
            other_sections="\n".join(f"- {title}" for title in other_sections) or "(none)",
            already_covered=(
                "SUBSECTIONS ALREADY WRITTEN IN EARLIER SECTIONS (do not repeat these):\n"
                + "\n".join(f"- {item}" for item in already_covered)
                + "\n\n"
            )
            if already_covered
            else "",
            ped_guard=PED_CONTEXT_GUARD,
            ped_context=ped_context,
            evidence=format_evidence(
                window, excerpt_chars=int(self.config.get("generation.evidence_excerpt_chars", 900))
            ),
        )
        result = self.llm.structured(
            self.model,
            prompt,
            OUTLINE_SCHEMA,
            system=ORGANIZER_SYSTEM,
            temperature=float(self.config.get("generation.organizer_temperature", 0.2)),
            num_predict=int(self.config.get("generation.organizer_num_predict", 2000)),
            default={"subsections": []},
        )

        valid_ids = {item.label for item in window}
        subsections: list[Subsection] = []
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
            subsections.append(
                Subsection(
                    title=title,
                    focus=" ".join(str(entry.get("focus", "")).split()),
                    evidence_ids=ids,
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
        else:
            assigned = {
                identifier for subsection in subsections for identifier in subsection.evidence_ids
            }
            excluded = set(_string_list(result.get("excluded_evidence_ids"), limit=limit))
            orphans = [item.label for item in window if item.label not in assigned and item.label not in excluded]
            if orphans:
                # Evidence the organizer neither placed nor rejected is attached
                # to the closest subsection rather than silently discarded.
                subsections[-1].evidence_ids.extend(orphans)

        return Outline(
            section_id=section.id,
            subsections=subsections,
            excluded_evidence_ids=[
                identifier
                for identifier in _string_list(result.get("excluded_evidence_ids"), limit=limit)
                if identifier in valid_ids
            ],
            belongs_elsewhere=_string_list(result.get("belongs_elsewhere")),
            tensions=_string_list(result.get("tensions")),
            coverage_note=" ".join(str(result.get("coverage_note", "")).split()),
            model=self.model,
            fallback_reason=fallback,
        )

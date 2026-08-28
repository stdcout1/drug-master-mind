"""Section writing.

The writer's inputs are deliberately narrow: the outline for this section, the
evidence the organizer assigned to it, the titles of the other sections so it can
cross-reference instead of repeating, and the audience context. It does not see
the corpus, the retrieval plan, or the other sections' prose.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from dmm.config import SectionSpec
from dmm.generation.organizer import Outline
from dmm.generation.prompts import (
    PED_CONTEXT_GUARD,
    WRITER_INSTRUCTIONS,
    WRITER_SYSTEM,
    format_evidence,
)
from dmm.models.ollama_client import LocalLLM, ModelError
from dmm.retrieval.hybrid_retriever import Evidence

WRITER_PROMPT = """Write one section of a reference document about {drug}.

SECTION: {heading}

WHAT THIS SECTION IS FOR:
{objective}

STRUCTURE TO FOLLOW (write these subsections, in this order, using `###` headings):
{outline}

{tensions}THE OTHER SECTIONS OF THIS DOCUMENT (do not write their content here; refer to them by name \
when a reader needs to be pointed there):
{other_sections}

{already_covered}{instructions}

FORMAT

Start directly with the first `###` subsection heading, or with prose if the structure above lists \
no subsections. Do not write the section's own `## {heading}` heading — it is added for you. Do not \
write a preamble, a summary line, a conclusion, or a list of references. Prose paragraphs, not \
bullet lists, unless the material is genuinely a list of discrete items. Do not include any \
bracketed evidence markers such as [E1] in your output.

EVIDENCE

Everything factual you write must come from the evidence below. Where the evidence is thin for a \
subsection, write less. Where it is absent, do not write the subsection at all.

{ped_guard}

READER CONTEXT:
{ped_context}

EVIDENCE:
{evidence}"""

_EVIDENCE_MARKER = re.compile(r"\s*\[E\d+(?:\s*,\s*E?\d+)*\]")
_META_LINE = re.compile(
    r"^\s*(here (is|are)\b|this section\b.*\b(covers|describes|will)\b|based on the (provided|given|supplied)\b"
    r"|the (evidence|passages?|transcripts?|sources?|corpus|material) (provided|given|above|below|shows|suggests that the)\b"
    r"|note:|okay[,.]|sure[,.])",
    re.IGNORECASE,
)


@dataclass
class WrittenSection:
    section_id: str
    heading: str
    markdown: str
    subsection_titles: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    model: str = ""
    word_count: int = 0
    problem: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "heading": self.heading,
            "model": self.model,
            "word_count": self.word_count,
            "subsection_titles": self.subsection_titles,
            "evidence_ids": self.evidence_ids,
            "problem": self.problem,
        }


def clean_section_markdown(text: str, heading: str, *, strip_markers: bool) -> str:
    """Remove scaffolding a local model adds despite instructions."""
    lines = text.replace("\r\n", "\n").split("\n")
    cleaned: list[str] = []
    started = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            continue
        # Drop a repeated section heading or any level-1/2 heading the model
        # invents; only `###` and deeper belong inside a section body.
        if re.match(r"^#{1,2}\s", stripped):
            if stripped.lstrip("#").strip().lower() == heading.lower():
                continue
            line = "###" + stripped.lstrip("#")
            stripped = line.strip()
        if not started:
            if not stripped or _META_LINE.match(stripped):
                continue
            started = True
        cleaned.append(line.rstrip())

    body = "\n".join(cleaned).strip()
    if strip_markers:
        body = _EVIDENCE_MARKER.sub("", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


class SectionWriter:
    def __init__(self, llm: LocalLLM, config) -> None:
        self.llm = llm
        self.config = config
        self.model = str(config.get("generation.writer_model"))

    def write(
        self,
        *,
        drug: str,
        section: SectionSpec,
        outline: Outline,
        evidence: Sequence[Evidence],
        other_sections: Sequence[str],
        already_covered: Sequence[str],
        ped_context: str,
    ) -> WrittenSection:
        by_label = {item.label: item for item in evidence}
        selected_labels = outline.used_evidence_ids() or [item.label for item in evidence]
        limit = int(self.config.get("generation.writer_evidence_limit", 45))
        selected = [by_label[label] for label in selected_labels if label in by_label][:limit]

        if self.config.get("generation.writer_backfill", True) and len(selected) < limit:
            # The organizer decides structure, not what the section is allowed to
            # know. Left as a gatekeeper it starves the writer -- one trenbolone
            # run handed the pharmacokinetics section 10 of 45 items, having
            # excluded the chunk that carried the active-life figure, and then
            # recorded in its own coverage note that no such figure was
            # available. Its exclusions stay advisory: items it neither placed
            # nor rejected come back first, then the ones it rejected, both in
            # retrieval order.
            placed = {item.label for item in selected}
            rejected = set(outline.excluded_evidence_ids)
            for pass_over_rejects in (False, True):
                for item in evidence:
                    if len(selected) >= limit:
                        break
                    if item.label in placed:
                        continue
                    if (item.label in rejected) is not pass_over_rejects:
                        continue
                    selected.append(item)
                    placed.add(item.label)

        if not selected:
            return WrittenSection(
                section_id=section.id,
                heading=section.heading,
                markdown="",
                model=self.model,
                problem="no evidence available for this section",
            )

        outline_text = "\n".join(
            f"### {subsection.title}\n    {subsection.focus}".rstrip()
            for subsection in outline.subsections
            if subsection.title
        ) or "(no subsections; write continuous prose covering the objective)"

        tensions = ""
        if outline.tensions:
            tensions = (
                "TRADE-OFFS AND DISAGREEMENTS TO EXPLAIN RATHER THAN SMOOTH OVER:\n"
                + "\n".join(f"- {item}" for item in outline.tensions)
                + "\n\n"
            )

        covered = ""
        if already_covered:
            covered = (
                "ALREADY COVERED EARLIER IN THIS DOCUMENT (do not restate; point to it instead):\n"
                + "\n".join(f"- {item}" for item in already_covered)
                + "\n\n"
            )

        prompt = WRITER_PROMPT.format(
            drug=drug,
            heading=section.heading,
            objective=section.objective,
            outline=outline_text,
            tensions=tensions,
            other_sections="\n".join(f"- {title}" for title in other_sections) or "(none)",
            already_covered=covered,
            instructions=WRITER_INSTRUCTIONS,
            ped_guard=PED_CONTEXT_GUARD,
            ped_context=ped_context,
            evidence=format_evidence(
                selected,
                excerpt_chars=int(self.config.get("generation.evidence_excerpt_chars", 900)),
            ),
        )

        try:
            raw = self.llm.complete(
                self.model,
                prompt,
                system=WRITER_SYSTEM,
                temperature=float(self.config.get("generation.writer_temperature", 0.4)),
                num_predict=int(self.config.get("generation.writer_num_predict", 2600)),
            )
        except ModelError as exc:
            return WrittenSection(
                section_id=section.id,
                heading=section.heading,
                markdown="",
                model=self.model,
                problem=f"writer failed: {exc}",
            )

        body = clean_section_markdown(
            raw,
            section.heading,
            strip_markers=not bool(self.config.get("report.inline_evidence_ids", False)),
        )
        titles = [line.lstrip("#").strip() for line in body.split("\n") if line.strip().startswith("###")]
        return WrittenSection(
            section_id=section.id,
            heading=section.heading,
            markdown=body,
            subsection_titles=titles,
            evidence_ids=[item.label for item in selected],
            model=self.model,
            word_count=len(body.split()),
            problem=None if body else "writer returned an empty section",
        )

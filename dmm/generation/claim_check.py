"""Did the written section keep what the plan committed to?

The organizer promotes a handful of grounded details per section. This checks
the written prose for them, deterministically and for free, and writes the
answer to ``claim_coverage.json`` so a report that lost a figure can be read
back rather than re-run.

Only promoted details are checked. Verifying that all forty-five evidence items
appear would be a different and much worse system: it would force every number
in a header block into every section that retrieved it, which is the failure the
grounded-detail design exists to avoid in the first place.

What "checked" means is deliberately narrow:

* a number the detail carries has to appear in the prose *as that number*.
  ``2-3 days`` is one expression, so a section that says "2 mg" somewhere and
  "3 weeks" somewhere else has not preserved it;
* the detail's distinctive grounded vocabulary has to appear, so a detail with
  no numbers is not silently unverifiable.

When something is missing the repair path rewrites the section rather than
regenerating it: one call, given the prose it already produced and the specific
details it dropped. Regenerating would re-roll every other decision the section
made, and there is no reason to believe the second roll is better.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from dmm.config import SectionSpec
from dmm.generation.grounding import KeyDetail, number_expressions
from dmm.generation.organizer import Outline
from dmm.generation.prompts import WRITER_SYSTEM
from dmm.models.ollama_client import LocalLLM, ModelError
from dmm.retrieval.text import content_terms

PRESENT = "present"
PARTIAL = "partial"
MISSING = "missing"
UNCHECKED = "unchecked"

# Term anchors per detail. A handful of distinctive words is enough to tell
# "the section says this" from "the section does not"; more of them only adds
# ways for a legitimate rephrasing to look like a loss.
MAX_TERM_ANCHORS = 4
MIN_ANCHOR_CHARS = 5

REPAIR_SYSTEM = WRITER_SYSTEM

REPAIR_PROMPT = """The section below is finished prose about {drug}. It is missing specific factual \
details it was supposed to contain.

Add them. Change as little as possible: keep every existing paragraph, its order, its headings, and \
its wording except where a detail has to be worked in. Do not rewrite, do not restructure, do not \
expand anything else, and do not add a preamble or a note about what you changed.

Each detail belongs in the subsection named above it. Put the specific value, range, unit, ratio or \
name into the prose as given — a sentence saying the fact is worth more than a sentence describing \
that there is a fact. Do not add precision beyond what the detail carries, do not generalise a \
source-specific observation, and keep whatever hedging the detail carries. Do not add anything the \
details below do not contain.

MISSING DETAILS:
{missing}

SECTION:
{section}

Return the complete revised section, starting at its first `###` heading. No commentary."""


@dataclass
class DetailCoverage:
    """One planned detail, and whether the prose appears to carry it."""

    detail: str
    subsection: str
    evidence_ids: list[str] = field(default_factory=list)
    spans: list[dict[str, Any]] = field(default_factory=list)
    number_anchors: list[str] = field(default_factory=list)
    term_anchors: list[str] = field(default_factory=list)
    missing_numbers: list[str] = field(default_factory=list)
    missing_terms: list[str] = field(default_factory=list)
    status: str = UNCHECKED

    def as_dict(self) -> dict[str, Any]:
        return {
            "detail": self.detail,
            "subsection": self.subsection,
            "status": self.status,
            "evidence_ids": self.evidence_ids,
            "supporting_spans": self.spans,
            "number_anchors": self.number_anchors,
            "term_anchors": self.term_anchors,
            "missing_numbers": self.missing_numbers,
            "missing_terms": self.missing_terms,
        }


def _show(expression: Sequence[str]) -> str:
    return "-".join(expression)


def _number_anchors(detail: KeyDetail) -> set[tuple[str, ...]]:
    """Numbers the prose has to carry, written the way the detail wrote them.

    Number-words are read as numbers, but a bare small one is not treated as a
    figure: "one of the routes" would otherwise commit the section to the
    number 1. A spelled-out number survives as an anchor when it is part of a
    range, or when it is large enough that prose would not have used the word
    casually.
    """
    digits = number_expressions(detail.detail, words=False)
    anchors = set(digits)
    for expression in number_expressions(detail.detail) - digits:
        if len(expression) > 1 or float(expression[0]) >= 4:
            anchors.add(expression)
    return anchors


def _term_anchors(detail: KeyDetail) -> list[str]:
    """Distinctive words the detail and its source wording agree on."""
    grounded = content_terms(" ".join(detail.span_texts()))
    terms = [
        term
        for term in sorted(content_terms(detail.detail) & grounded)
        if len(term) >= MIN_ANCHOR_CHARS and not term.isdigit()
    ]
    # Longest first: a rare compound word discriminates far better than a
    # five-letter one that half the corpus uses.
    terms.sort(key=lambda term: (-len(term), term))
    return terms[:MAX_TERM_ANCHORS]


def check_detail(detail: KeyDetail, subsection: str, markdown: str) -> DetailCoverage:
    written_numbers = number_expressions(markdown)
    written_terms = content_terms(markdown)

    numbers = _number_anchors(detail)
    terms = _term_anchors(detail)
    missing_numbers = sorted(numbers - written_numbers)
    missing_terms = [term for term in terms if term not in written_terms]

    if missing_numbers:
        status = MISSING
    elif not numbers and not terms:
        status = UNCHECKED
    elif terms and len(missing_terms) == len(terms) and not numbers:
        # Nothing of it landed at all.
        status = MISSING
    elif missing_terms:
        status = PARTIAL
    else:
        status = PRESENT

    return DetailCoverage(
        detail=detail.detail,
        subsection=subsection,
        evidence_ids=list(detail.evidence_ids),
        spans=[span.as_dict() for span in detail.spans],
        number_anchors=sorted(_show(item) for item in numbers),
        term_anchors=terms,
        missing_numbers=[_show(item) for item in missing_numbers],
        missing_terms=missing_terms,
        status=status,
    )


def check_coverage(markdown: str, outline: Outline) -> list[DetailCoverage]:
    """Every promoted detail, checked against the written section."""
    return [
        check_detail(detail, title, markdown)
        for title, details in outline.planned_details()
        for detail in details
    ]


def coverage_report(coverage: Sequence[DetailCoverage], **extra: Any) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for item in coverage:
        counts[item.status] = counts.get(item.status, 0) + 1
    return {
        "planned_details": len(coverage),
        "by_status": counts,
        **extra,
        "details": [item.as_dict() for item in coverage],
    }


def format_missing(coverage: Sequence[DetailCoverage]) -> str:
    blocks: list[str] = []
    for item in coverage:
        if item.status != MISSING:
            continue
        lines = [f"In the subsection \"{item.subsection}\":" if item.subsection else "In this section:"]
        lines.append(f"- {item.detail}")
        for span in item.spans:
            lines.append(f"    source wording: \"{span['text']}\"")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


class ClaimRepairer:
    """A narrow second pass over the writer's own output.

    Runs only when a promoted detail is missing, is capped by configuration, and
    keeps the original section whenever the revision looks worse -- shorter
    prose in exchange for one recovered figure is not a trade worth making
    silently.
    """

    # A revision that comes back much shorter has rewritten rather than edited.
    MIN_LENGTH_RATIO = 0.8

    def __init__(self, llm: LocalLLM, config) -> None:
        self.llm = llm
        self.config = config
        self.model = str(config.get("generation.writer_model"))

    @property
    def enabled(self) -> bool:
        return bool(self.config.get("generation.claim_repair.enabled", True))

    @property
    def max_attempts(self) -> int:
        return max(0, int(self.config.get("generation.claim_repair.max_attempts", 1)))

    def repair(
        self,
        *,
        drug: str,
        section: SectionSpec,
        markdown: str,
        outline: Outline,
        clean: Any,
    ) -> tuple[str, dict[str, Any]]:
        """Return the section text and a record of what the repair pass did.

        ``clean`` is the writer's own markdown cleaner, passed in so a repaired
        section goes through exactly the same scaffolding removal as an
        unrepaired one.
        """
        coverage = check_coverage(markdown, outline)
        record: dict[str, Any] = {
            "section_id": section.id,
            "enabled": self.enabled,
            "attempts": [],
            "before": coverage_report(coverage),
        }
        if not self.enabled or not markdown:
            record["outcome"] = "skipped"
            record["coverage"] = coverage
            return markdown, record

        current = markdown
        for attempt in range(1, self.max_attempts + 1):
            missing = [item for item in coverage if item.status == MISSING]
            if not missing:
                break
            prompt = REPAIR_PROMPT.format(
                drug=drug, missing=format_missing(coverage), section=current
            )
            try:
                raw = self.llm.complete(
                    self.model,
                    prompt,
                    system=REPAIR_SYSTEM,
                    temperature=float(self.config.get("generation.writer_temperature", 0.0)),
                    num_predict=int(
                        self.config.get("generation.claim_repair.num_predict", 2600)
                    ),
                    seed=_seed(self.config),
                    role="claim_repair",
                )
            except ModelError as exc:
                record["attempts"].append(
                    {"attempt": attempt, "targeted": len(missing), "outcome": f"failed: {exc}"}
                )
                break

            revised = clean(raw)
            if len(revised) < len(current) * self.MIN_LENGTH_RATIO:
                record["attempts"].append(
                    {
                        "attempt": attempt,
                        "targeted": len(missing),
                        "outcome": "rejected: revision lost too much of the section",
                        "chars_before": len(current),
                        "chars_after": len(revised),
                    }
                )
                break

            revised_coverage = check_coverage(revised, outline)
            recovered = sum(
                1
                for before, after in zip(coverage, revised_coverage)
                if before.status == MISSING and after.status != MISSING
            )
            record["attempts"].append(
                {
                    "attempt": attempt,
                    "targeted": len(missing),
                    "recovered": recovered,
                    "outcome": "applied",
                    "chars_before": len(current),
                    "chars_after": len(revised),
                }
            )
            current, coverage = revised, revised_coverage

        record["after"] = coverage_report(coverage)
        record["outcome"] = "revised" if current != markdown else record.get("outcome", "unchanged")
        record["coverage"] = coverage
        return current, record


def _seed(config) -> int | None:
    value = config.get("generation.writer_seed")
    return None if value is None else int(value)

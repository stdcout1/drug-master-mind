"""Coverage check: what might retrieval have missed?

After the first pass, a second model looks at what came back and at what was
searched for, and names topics that plausibly exist in the corpus but are not
represented. It returns *queries*, never answers — an invented gap that the
corpus cannot fill simply retrieves nothing, which is harmless. An unnoticed gap
is the failure mode this exists to catch.

Iterations are capped by configuration so a model that always finds one more
thing to look for cannot loop indefinitely.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from dmm.config import SectionSpec
from dmm.models.ollama_client import LocalLLM
from dmm.retrieval.hybrid_retriever import Evidence

COVERAGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "gaps": {"type": "array", "items": {"type": "string"}},
        "additional_queries": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["gaps", "additional_queries"],
}

COVERAGE_SYSTEM = (
    "You audit the completeness of a retrieval pass and propose further search "
    "queries. You never answer the underlying question and never state facts "
    "about any substance."
)

COVERAGE_PROMPT = """A retrieval system searched a transcript corpus for material to write one section \
of a report about {drug}. Judge what may still be missing.

SECTION: {heading}

SECTION OBJECTIVE:
{objective}

QUERIES ALREADY EXECUTED:
{executed}

WHAT WAS RETRIEVED (abbreviated):
{retrieved}

Identify aspects of the section objective that are plausibly discussed somewhere in a corpus about \
drugs and performance enhancement but are absent or thinly covered above. Consider:
- named mechanisms, targets, enzymes, transporters, or receptors not represented;
- biomarkers or laboratory markers not represented;
- effects on the reader goals listed below that were never searched for;
- specific adverse effects, interactions, populations, or time courses not represented;
- terminology a speaker might use that the executed queries did not cover.

Then write search queries that would retrieve that material.

Rules:
- `gaps` is a short list of plain statements about what is missing or thin. Do not answer the gap.
- `additional_queries` are short search queries, two to six words, one concept each.
- Do not repeat a query that was already executed.
- Do not assume the substance actually has an effect you are proposing to search for.
- If retrieval genuinely looks complete, return empty lists.
- Return at most {count} additional queries.

READER GOALS (context for judging what is worth searching; not facts about {drug}):
{ped_context}

Return JSON: {{"gaps": ["..."], "additional_queries": ["..."]}}"""


@dataclass
class CoverageResult:
    iteration: int
    gaps: list[str] = field(default_factory=list)
    additional_queries: list[str] = field(default_factory=list)
    model: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "model": self.model,
            "gaps": self.gaps,
            "additional_queries": self.additional_queries,
        }


def evidence_digest(evidence: Sequence[Evidence], *, limit: int = 60, chars: int = 200) -> str:
    """A compact view of what retrieval found, for the coverage model."""
    if not evidence:
        return "(nothing retrieved)"
    lines = [item.digest(chars) for item in evidence[:limit]]
    if len(evidence) > limit:
        lines.append(f"... and {len(evidence) - limit} further items")
    return "\n".join(lines)


class CoverageChecker:
    def __init__(self, llm: LocalLLM, config) -> None:
        self.llm = llm
        self.config = config
        self.model = str(config.get("generation.coverage_model"))

    @property
    def max_iterations(self) -> int:
        return max(0, int(self.config.get("retrieval.max_coverage_iterations", 2)))

    def check(
        self,
        *,
        drug: str,
        section: SectionSpec,
        executed_queries: Sequence[str],
        evidence: Sequence[Evidence],
        ped_context: str,
        iteration: int,
    ) -> CoverageResult:
        count = int(self.config.get("retrieval.planner_query_count", 18))
        prompt = COVERAGE_PROMPT.format(
            drug=drug,
            heading=section.heading,
            objective=section.objective,
            executed="\n".join(f"- {query}" for query in executed_queries) or "(none)",
            retrieved=evidence_digest(evidence),
            count=count,
            ped_context=ped_context,
        )
        result = self.llm.structured(
            self.model,
            prompt,
            COVERAGE_SCHEMA,
            system=COVERAGE_SYSTEM,
            temperature=float(self.config.get("generation.coverage_temperature", 0.3)),
            num_predict=int(self.config.get("generation.coverage_num_predict", 1000)),
            default={"gaps": [], "additional_queries": []},
            role="coverage",
        )

        executed_keys = {" ".join(query.lower().split()) for query in executed_queries}
        additional: list[str] = []
        for value in result.get("additional_queries") or []:
            if not isinstance(value, str):
                continue
            query = " ".join(value.split()).strip(" .?:-")
            key = query.lower()
            if not query or key in executed_keys or len(query) > 120:
                continue
            executed_keys.add(key)
            additional.append(query)
            if len(additional) >= count:
                break

        gaps = [
            " ".join(str(value).split())
            for value in (result.get("gaps") or [])
            if isinstance(value, str) and value.strip()
        ][:20]
        return CoverageResult(
            iteration=iteration, gaps=gaps, additional_queries=additional, model=self.model
        )

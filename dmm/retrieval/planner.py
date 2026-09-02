"""Section-level retrieval planning.

The planner's only job is to decide what to search for. It is explicitly told
not to answer the question, because the answer must come from the corpus.

``PED.md`` enters here as audience context: it tells the planner that a reader
cares about IGF-1, hematocrit, recovery, and lipids, which is a reason to
*search* for those relationships. It is never a reason to assert one. A planner
that reads "GH users want high IGF-1" should emit the query "<drug> IGF-1", not
a belief about what the drug does to IGF-1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from dmm.config import SectionSpec
from dmm.models.ollama_client import LocalLLM

PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "general_queries": {"type": "array", "items": {"type": "string"}},
        "ped_context_queries": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["general_queries", "ped_context_queries"],
}

PLANNER_SYSTEM = (
    "You plan search queries for a retrieval system over a corpus of transcripts "
    "about drugs, hormones, and performance-enhancing substances. You produce "
    "search queries only. You never answer questions and never state facts about "
    "any substance."
)

PLANNER_PROMPT = """Generate search queries that will retrieve everything in the corpus relevant to \
one section of a report about {drug}.

SUBSTANCE: {drug}
ALSO KNOWN AS: {aliases}

SECTION: {heading}

SECTION OBJECTIVE:
{objective}
{drug_context}
Produce two lists.

`general_queries`: pharmacological and physiological searches for this section — mechanisms, \
targets, pathways, effects, properties, and terminology a knowledgeable speaker would use when \
discussing this. Include the specific named entities worth searching for directly: receptors, \
enzymes, transporters, hormones, biomarkers, organs, and related compounds.

`ped_context_queries`: searches that connect this substance to what the audience described below \
cares about. Pick the dimensions that could plausibly apply to this substance and this section, \
and search for each one by name.

CRITICAL: the audience document tells you what readers care about. It is NOT evidence that this \
substance affects any of it. Your job is to search the corpus and find out. Write \
"{drug} IGF-1", never "how {drug} lowers IGF-1".

Rules for every query:
- Keep queries short: two to six words, the way a search index is queried.
- Combine the substance name with one specific concept per query.
- Vary the vocabulary. Include both the technical term and the everyday term a speaker might use.
- Include queries for entities that are only plausibly related; a query that returns nothing is cheap.
- Do not write questions, sentences, or instructions.
- Produce roughly {count} queries in total, split between the two lists.

AUDIENCE CONTEXT (what readers care about — not facts about {drug}):
{ped_context}

Return JSON: {{"general_queries": ["..."], "ped_context_queries": ["..."]}}"""


@dataclass
class RetrievalPlan:
    section_id: str
    general_queries: list[str] = field(default_factory=list)
    ped_context_queries: list[str] = field(default_factory=list)
    seed_queries: list[str] = field(default_factory=list)
    model: str = ""
    fallback_reason: str | None = None

    @property
    def queries(self) -> list[str]:
        merged: list[str] = []
        seen: set[str] = set()
        for query in self.seed_queries + self.general_queries + self.ped_context_queries:
            key = " ".join(query.lower().split())
            if key and key not in seen:
                seen.add(key)
                merged.append(query.strip())
        return merged

    def as_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "model": self.model,
            "fallback_reason": self.fallback_reason,
            "seed_queries": self.seed_queries,
            "general_queries": self.general_queries,
            "ped_context_queries": self.ped_context_queries,
            "executed_queries": self.queries,
        }


def _clean(values: Any, drug: str, limit: int) -> list[str]:
    if not isinstance(values, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            continue
        query = " ".join(value.split()).strip(" .?:-")
        if not query or len(query) < 3 or len(query) > 120:
            continue
        key = query.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(query)
        if len(out) >= limit:
            break
    return out


def expand_seeds(section: SectionSpec, drug: str, aliases: Sequence[str]) -> list[str]:
    """Deterministic baseline queries.

    These run whether or not the planner model cooperates, so a section always
    retrieves something and a planner failure degrades quality instead of
    producing an empty report.
    """
    names = [drug, *[alias for alias in aliases if alias.lower() != drug.lower()]]
    queries: list[str] = []
    for template in section.seed_queries or []:
        for name in names[:3]:
            queries.append(template.format(drug=name).strip())
    for name in names[:3]:
        queries.append(name)
    seen: set[str] = set()
    unique: list[str] = []
    for query in queries:
        key = query.lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(query)
    return unique


class RetrievalPlanner:
    def __init__(self, llm: LocalLLM, config) -> None:
        self.llm = llm
        self.config = config
        self.model = str(config.get("generation.planner_model"))

    def plan(
        self,
        *,
        drug: str,
        aliases: Sequence[str],
        section: SectionSpec,
        ped_context: str,
        drug_context: str = "",
    ) -> RetrievalPlan:
        count = int(self.config.get("retrieval.planner_query_count", 18))
        context_block = ""
        if drug_context.strip():
            context_block = (
                "\nWHAT THE CORPUS ALREADY SHOWED ABOUT THIS SUBSTANCE (use it to pick better "
                "search terms; it is not the section's answer):\n"
                f"{drug_context.strip()}\n"
            )

        prompt = PLANNER_PROMPT.format(
            drug=drug,
            aliases=", ".join(aliases) or "none recorded",
            heading=section.heading,
            objective=section.objective,
            drug_context=context_block,
            count=count,
            ped_context=ped_context,
        )
        result = self.llm.structured(
            self.model,
            prompt,
            PLAN_SCHEMA,
            system=PLANNER_SYSTEM,
            temperature=float(self.config.get("generation.planner_temperature", 0.3)),
            num_predict=int(self.config.get("generation.planner_num_predict", 1200)),
            default={"general_queries": [], "ped_context_queries": []},
            role="planner",
        )
        general = _clean(result.get("general_queries"), drug, count)
        ped = _clean(result.get("ped_context_queries"), drug, count)
        fallback = None if (general or ped) else "planner returned no usable queries"
        return RetrievalPlan(
            section_id=section.id,
            general_queries=general,
            ped_context_queries=ped,
            seed_queries=expand_seeds(section, drug, aliases),
            model=self.model,
            fallback_reason=fallback,
        )

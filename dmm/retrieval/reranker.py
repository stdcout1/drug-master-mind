"""Optional reranking of the fused evidence set.

Default mode is ``rrf``: keep the fusion order and rerank nothing. Fusion across
many queries and several channels is already a strong ordering, and any reranker
that scores items against a single query representation tends to *reduce* recall
for exactly the scattered, tangential passage this pipeline exists to find.

``llm`` mode scores each item against the section objective with a local model.
It is available when a section pulls in more evidence than the writer can use
and the ordering matters. A cross-encoder mode is left unimplemented rather than
half-implemented: it needs a local transformer runtime this project does not
otherwise require.
"""

from __future__ import annotations

from typing import Any, Sequence

from dmm.config import SectionSpec
from dmm.models.ollama_client import LocalLLM
from dmm.retrieval.hybrid_retriever import Evidence

RERANK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "scores": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "relevance": {"type": "integer", "minimum": 0, "maximum": 3},
                },
                "required": ["id", "relevance"],
            },
        }
    },
    "required": ["scores"],
}

RERANK_SYSTEM = (
    "You judge whether retrieved passages are relevant to a report section. You "
    "output relevance scores only."
)

RERANK_PROMPT = """Score how useful each passage is for writing this report section about {drug}.

SECTION: {heading}
OBJECTIVE: {objective}

Scale:
3 - directly addresses the objective with substantive detail
2 - partially relevant, or relevant background
1 - mentions the substance or topic but adds little to this section
0 - not relevant to this section

Judge relevance to THIS section only. Do not judge whether a claim is true.
Score every passage listed.

PASSAGES:
{passages}

Return JSON: {{"scores": [{{"id": "E1", "relevance": 2}}]}}"""


class Reranker:
    def __init__(self, llm: LocalLLM | None, config) -> None:
        self.llm = llm
        self.config = config
        self.mode = str(config.get("retrieval.rerank.mode", "rrf")).lower()
        self.model = str(config.get("retrieval.rerank.model", ""))
        self.batch_size = int(config.get("retrieval.rerank.batch_size", 10))

    def rerank(
        self, evidence: list[Evidence], *, drug: str, section: SectionSpec, limit: int
    ) -> list[Evidence]:
        if self.mode == "llm" and self.llm is not None and evidence:
            evidence = self._llm_rerank(evidence, drug=drug, section=section)
        elif self.mode not in {"rrf", "llm"}:
            raise ValueError(
                f"unsupported retrieval.rerank.mode {self.mode!r}; use 'rrf' or 'llm'"
            )
        selected = evidence[:limit]
        for position, item in enumerate(selected, start=1):
            item.label = f"E{position}"
        return selected

    def _llm_rerank(
        self, evidence: list[Evidence], *, drug: str, section: SectionSpec
    ) -> list[Evidence]:
        by_label = {item.label: item for item in evidence}
        relevance: dict[str, int] = {}
        for start in range(0, len(evidence), self.batch_size):
            window = evidence[start : start + self.batch_size]
            passages = "\n".join(item.digest(400) for item in window)
            result = self.llm.structured(
                self.model,
                RERANK_PROMPT.format(
                    drug=drug,
                    heading=section.heading,
                    objective=section.objective,
                    passages=passages,
                ),
                RERANK_SCHEMA,
                system=RERANK_SYSTEM,
                temperature=0.0,
                num_predict=400,
                default={"scores": []},
                role="rerank",
            )
            for entry in result.get("scores") or []:
                if not isinstance(entry, dict):
                    continue
                label = str(entry.get("id", "")).strip()
                try:
                    score = int(entry.get("relevance", 0))
                except (TypeError, ValueError):
                    continue
                if label in by_label:
                    relevance[label] = max(0, min(3, score))

        # An unscored item keeps a neutral score rather than being demoted for a
        # model's omission, and fusion score breaks ties.
        return sorted(
            evidence,
            key=lambda item: (-relevance.get(item.label, 2), -item.score, item.doc_id),
        )


def summarize_reranking(evidence: Sequence[Evidence]) -> list[dict[str, Any]]:
    return [
        {
            "evidence_id": item.label,
            "kind": item.kind,
            "doc_id": item.doc_id,
            "score": round(item.score, 6),
            "channels": item.channels,
            "matched_query_count": len(item.matched_queries),
        }
        for item in evidence
    ]

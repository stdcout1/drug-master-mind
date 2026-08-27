#!/usr/bin/env python3
"""Use MedGemma to screen a bounded literature survey into an evidence layer."""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path
from typing import Any


def chat(model: str, prompt: str) -> str:
    request = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps({"model": model, "stream": False, "messages": [{"role": "user", "content": prompt}], "format": "json", "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 4096}}).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.loads(response.read().decode("utf-8"))["message"]["content"]


def normalize_screening(value: dict[str, Any], paper_id: str, goal_ids: list[str]) -> dict[str, Any]:
    """Repair a common MedGemma shape error while retaining source-grounded content."""
    if isinstance(value.get("include"), list):
        nested = value["include"][0] if value["include"] else {}
        value = {"paper_id": paper_id, "include": bool(nested), **nested}
    value["paper_id"] = value.get("paper_id") or paper_id
    value["include"] = bool(value.get("include"))
    raw_claims = value.get("claims") if isinstance(value.get("claims"), list) else []
    value["claims"] = []
    for claim in raw_claims:
        required = ("exact_effect", "measure", "magnitude", "units", "comparator", "time_frame", "mechanism", "mechanism_evidence", "source_passage")
        if not all(isinstance(claim.get(field), str) and claim[field].strip() for field in required):
            continue
        # Broad organ-system labels are not actionable evidence summaries.
        if re.fullmatch(r"(?:adverse )?effects? on (?:the )?[a-z -]+", claim["exact_effect"].strip(), re.I):
            continue
        if claim["magnitude"].strip().lower() == "not reported in supplied text":
            continue
        if not re.search(r"\d", claim["magnitude"]):
            continue
        effect_terms = [term[:6] for term in re.findall(r"[a-z]{5,}", claim["exact_effect"].lower())]
        passage_terms = {term[:6] for term in re.findall(r"[a-z]{5,}", claim["source_passage"].lower())}
        if effect_terms and not all(term in passage_terms for term in effect_terms):
            continue
        ids = claim.get("relevant_goal_ids", [])
        claim["relevant_goal_ids"] = [goal_id for goal_id in ids if goal_id in goal_ids]
        value["claims"].append(claim)
    if not value["claims"]:
        value["include"] = False
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="Screen literature candidates with MedGemma.")
    parser.add_argument("candidates", type=Path)
    parser.add_argument("--model", default="medgemma:4b")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--offset", type=int, default=0, help="Number of candidate records or full-text passages to skip.")
    parser.add_argument("--paper-id", action="append", default=[], help="Restrict screening to a PMID, DOI, PMCID, or source ID; repeat as needed.")
    parser.add_argument("--ped-guide", type=Path, default=Path("PED.md"))
    parser.add_argument("--ped-guidance", type=Path, default=Path("ped-guidance.json"))
    parser.add_argument("--fulltext", type=Path, default=None, help="Open-access-fulltext.json; screen its passages instead of abstracts.")
    parser.add_argument("--source-ideas", type=Path, default=None, help="Source-ideas.json to bind claims to originating project ideas.")
    args = parser.parse_args()
    survey = json.loads(args.candidates.read_text(encoding="utf-8"))
    ped_goals = args.ped_guide.read_text(encoding="utf-8")
    guidance = json.loads(args.ped_guidance.read_text(encoding="utf-8"))
    goal_ids = [goal["id"] for goal in guidance["goals"]]
    source_ideas_path = args.source_ideas or args.candidates.with_name("source-ideas.json")
    source_ideas = json.loads(source_ideas_path.read_text(encoding="utf-8")) if source_ideas_path.exists() else {"ideas": []}
    ideas_by_id = {item["idea_id"]: item for item in source_ideas["ideas"]}
    record_idea_ids = {}
    for item in survey["records"]:
        for value in (item.get("pmid"), item.get("doi"), item.get("pmcid")):
            if value:
                record_idea_ids[str(value)] = item.get("idea_ids", [])
    fulltext_path = args.fulltext
    screening_inputs = []
    if fulltext_path and fulltext_path.exists():
        fulltext = json.loads(fulltext_path.read_text(encoding="utf-8"))
        for document in fulltext["documents"]:
            for passage in document["passages"]:
                linked_ids = record_idea_ids.get(str(document.get("pmid"))) or record_idea_ids.get(str(document.get("doi"))) or record_idea_ids.get(str(document["paper_id"]), [])
                screening_inputs.append({"paper_id": document["paper_id"], "title": document["title"], "abstract": "", "pmid": document.get("pmid"), "doi": document.get("doi"), "idea_ids": linked_ids, "fulltext_passage_id": passage["passage_id"], "fulltext_passage": passage["text"]})
    else:
        screening_inputs = [{"paper_id": item.get("pmid") or item.get("doi") or item["sources"][0]["source_id"], "title": item["title"], "abstract": item.get("abstract", ""), "year": item.get("year"), "doi": item.get("doi"), "pmid": item.get("pmid"), "idea_ids": item.get("idea_ids", [])} for item in survey["records"]]
    if args.paper_id:
        requested = set(args.paper_id)
        screening_inputs = [study for study in screening_inputs if requested.intersection(str(value) for value in (study.get("paper_id"), study.get("pmid"), study.get("doi")) if value)]
    path = args.candidates.with_name("screened-studies.json")
    previous: list[dict[str, Any]] = []
    # Partial runs are used to investigate a specific source idea. Retain prior
    # decisions for other papers so each focused run extends the evidence bank.
    if (args.paper_id or args.offset) and path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        previous = [item for item in existing.get("screening", []) if isinstance(item, dict)]
    studies = []
    errors = []
    for study in screening_inputs[args.offset:args.offset + args.limit]:
        linked_ideas = [{key: ideas_by_id[idea_id].get(key) for key in ("idea_id", "statement", "research_question", "source_ids")} for idea_id in study.get("idea_ids", []) if idea_id in ideas_by_id]
        prompt = f"""Screen one study for source-derived research ideas about {survey['drug']}.

Use the full PED goals below to decide relevance. Include only source-supported
claims relevant to PED-user goals, performance, body composition, physiology,
biomarkers, adverse effects, interactions, administration, or evidence limits.
When originating source ideas are supplied, include a study only if its supplied
material directly addresses at least one of those ideas or its stated research
question. A broadly relevant Metformin paper is not enough. If it does not
address the linked idea, return include false and no claims.
Exclude unrelated uses, such as cancer mechanisms, unless the abstract directly
establishes a relevant PED physiology or safety implication. Use only the study
material supplied below; do not add medical knowledge.

Return one JSON object with exactly these keys: paper_id, include (true or
false), evidence_role (direct|indirect-human|animal|in-vitro|mechanistic|review|background-only|exclude), study_type, population, outcomes, reason, claims.
Every claim must include claim, population, exact_effect, measure, magnitude,
units, comparator, time_frame, mechanism, mechanism_evidence, limitations,
source_passage, and relevant_goal_ids. `relevant_goal_ids` may contain only these canonical IDs:
{json.dumps(goal_ids)}. If no claim is relevant, return include false and an
empty claims array.

Do not emit umbrella claims such as "adverse effects on tissue", "affects the
nervous system", or "improves performance". Emit a claim only if the supplied
text names the exact symptom, tissue finding, laboratory measure, physiological
change, or outcome. Copy reported numbers, units, comparator, and study duration
when present; otherwise use the exact string "not reported in supplied text".
For mechanism, state only a mechanism explicitly supported by the supplied text;
otherwise use "not reported in supplied text". `mechanism_evidence` must quote
the relevant source passage or be "not reported in supplied text".

PED GOALS:\n{ped_goals}

ORIGINATING SOURCE IDEAS:\n{json.dumps(linked_ideas, ensure_ascii=False)}

STUDY:\n{json.dumps(study, ensure_ascii=False)}"""
        try:
            screened = normalize_screening(json.loads(chat(args.model, prompt)), study["paper_id"], goal_ids)
            if not linked_ideas:
                screened["include"] = False
                screened["claims"] = []
            for claim in screened["claims"]:
                claim["idea_ids"] = [item["idea_id"] for item in linked_ideas]
                if study.get("fulltext_passage_id"):
                    claim["fulltext_passage_id"] = study["fulltext_passage_id"]
            studies.append(screened)
        except Exception as exc:
            errors.append({"paper_id": study["paper_id"], "error": str(exc)})
    screened_ids = {str(item["paper_id"]) for item in studies}
    merged_studies = [item for item in previous if str(item.get("paper_id")) not in screened_ids] + studies
    output = {"schema_version": 2, "drug": survey["drug"], "model": args.model, "ped_guide": str(args.ped_guide), "ped_guidance": str(args.ped_guidance), "source_ideas": str(source_ideas_path) if source_ideas_path.exists() else None, "candidate_file": str(args.candidates), "fulltext_file": str(fulltext_path) if fulltext_path else None, "screening": merged_studies, "errors": errors}
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    claims = []
    for screened in merged_studies:
        if not screened["include"]:
            continue
        for claim in screened["claims"]:
            claims.append({"paper_id": screened["paper_id"], "evidence_role": screened.get("evidence_role"), "study_type": screened.get("study_type"), **claim})
    claim_path = args.candidates.with_name("claim-bank.json")
    claim_idea_ids = {idea_id for claim in claims for idea_id in claim.get("idea_ids", [])}
    idea_ledger = [{"idea_id": idea["idea_id"], "statement": idea["statement"], "research_question": idea["research_question"], "source_ids": idea["source_ids"], "evidence_status": "externally_elaborated" if idea["idea_id"] in claim_idea_ids else "source_material_only"} for idea in source_ideas["ideas"]]
    claim_path.write_text(json.dumps({"schema_version": 2, "drug": survey["drug"], "source_screening": str(path), "source_ideas": str(source_ideas_path) if source_ideas_path.exists() else None, "claim_count": len(claims), "idea_ledger": idea_ledger, "claims": claims}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[done] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

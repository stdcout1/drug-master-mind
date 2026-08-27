#!/usr/bin/env python3
"""Retrieve literature per source-derived idea, rather than per compound globally."""

from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from extract_key_ideas import parse_json, request
from retrieve_evidence import deduplicate, europe_pmc, pubmed, rank, semantic_scholar, title_key


QUERY_STOP_WORDS = {"a", "an", "and", "are", "by", "does", "evidence", "for", "how", "in", "including", "is", "it", "of", "on", "or", "the", "this", "to", "what", "whether", "which", "with"}


def record_key(record: dict[str, Any]) -> str:
    return str(record.get("doi") or record.get("pmid") or record.get("pmcid") or title_key(record["title"]))


def main() -> int:
    parser = argparse.ArgumentParser(description="Research source-derived ideas across three literature sources.")
    parser.add_argument("ideas", type=Path)
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--limit", type=int, default=15, help="Records fetched per source query.")
    parser.add_argument("--per-idea", type=int, default=12)
    parser.add_argument("--cache-dir", type=Path, default=Path("evidence-cache"))
    args = parser.parse_args()
    source_ideas = json.loads(args.ideas.read_text(encoding="utf-8"))
    idea_input = [{key: idea.get(key) for key in ("idea_id", "statement", "research_question", "outcomes", "mechanisms_mentioned", "related_substances")} for idea in source_ideas["ideas"]]
    prompt = f"""Generate retrieval terminology for these source-derived research ideas about {source_ideas['drug']}.
Do not decide whether any source idea is medically true. For each idea return JSON {{"plans":[{{"idea_id":"...","concept_groups":[["term", "synonym"]]}}]}}.
Each concept group represents alternatives for one biomedical concept. Include biomarker names, abbreviations, tissue names, adverse-event terms, and named pathways only when useful for retrieval. Do not include dose advice or factual conclusions.
IDEAS:\n{json.dumps(idea_input, ensure_ascii=False)}"""
    generated = parse_json(request(args.model, prompt)) or {"plans": []}
    plans = {item.get("idea_id"): item.get("concept_groups", []) for item in generated.get("plans", [])}
    candidates: list[dict[str, Any]] = []
    query_log = []
    for idea in source_ideas["ideas"]:
        groups = plans.get(idea["idea_id"], [])
        # A source idea itself remains a deterministic fallback query when Qwen omits it.
        alternatives = [" OR ".join(f'"{term}"' for term in group[:5] if isinstance(term, str) and term) for group in groups if isinstance(group, list)]
        queries = [f'"{source_ideas["drug"]}" AND ({term})' for term in alternatives[:4] if term]
        if not queries:
            terms = [term for term in re.findall(r"[A-Za-z0-9-]+", idea["research_question"] + " " + idea["statement"]) if term.lower() not in QUERY_STOP_WORDS]
            fallback_terms = " OR ".join(dict.fromkeys(terms[:12]))
            queries = [f'"{source_ideas["drug"]}" AND ({fallback_terms})']
        for query in queries:
            query_log.append({"idea_id": idea["idea_id"], "query": query})
            found = pubmed(query, args.limit, args.cache_dir) + europe_pmc(query, args.limit, args.cache_dir) + semantic_scholar(query, args.limit, args.cache_dir)
            for record in found:
                record["idea_ids"] = [idea["idea_id"]]
                record["retrieval_queries"] = [query]
            candidates.extend(found)
    records = deduplicate(candidates)
    # deduplicate() retains one bibliographic record; restore every source-idea
    # association that led to that paper before assessing per-idea coverage.
    associations: dict[str, dict[str, list[str]]] = {}
    for candidate in candidates:
        key = record_key(candidate)
        entry = associations.setdefault(key, {"idea_ids": [], "retrieval_queries": []})
        entry["idea_ids"].extend(candidate.get("idea_ids", []))
        entry["retrieval_queries"].extend(candidate.get("retrieval_queries", []))
    for record in records:
        linked = associations.get(record_key(record), {})
        record["idea_ids"] = list(dict.fromkeys(linked.get("idea_ids", record.get("idea_ids", []))))
        record["retrieval_queries"] = list(dict.fromkeys(linked.get("retrieval_queries", record.get("retrieval_queries", []))))
    selected: dict[str, dict[str, Any]] = {}
    coverage = []
    for idea in source_ideas["ideas"]:
        matching = [record for record in records if idea["idea_id"] in record["idea_ids"]]
        ranked = rank(" ".join([idea["statement"], idea["research_question"]]), matching)
        kept = ranked[:args.per_idea]
        coverage.append({"idea_id": idea["idea_id"], "query_count": sum(item["idea_id"] == idea["idea_id"] for item in query_log), "candidate_count": len(matching), "selected_count": len(kept), "evidence_status": "candidates_found" if kept else "no_candidates_found"})
        for record in kept:
            selected[record_key(record)] = record
    output = {"schema_version": 1, "generated_at": datetime.now(UTC).isoformat(), "drug": source_ideas["drug"], "source_ideas": str(args.ideas), "model": args.model, "query_log": query_log, "coverage": coverage, "candidate_count": len(candidates), "deduplicated_count": len(records), "records": list(selected.values())}
    path = args.ideas.with_name("candidates-by-idea.json")
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[done] {len(candidates)} candidates, {len(records)} deduplicated, {len(selected)} retained: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

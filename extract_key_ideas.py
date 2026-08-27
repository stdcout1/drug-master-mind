#!/usr/bin/env python3
"""Turn catalog and transcript source material into auditable research ideas."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


IDEA_FIELDS = ("use", "mechanism", "sideEffects", "dosage", "attributes", "notes")


def request(model: str, prompt: str) -> str:
    payload = {"model": model, "stream": False, "think": False, "messages": [{"role": "user", "content": prompt}], "format": "json", "options": {"temperature": 0, "num_ctx": 65536, "num_predict": 4096}}
    req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as response:
        return json.loads(response.read().decode("utf-8"))["message"]["content"]


def parse_json(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char == "{":
            try:
                value, _ = decoder.raw_decode(text[index:])
                if isinstance(value, dict):
                    return value
            except json.JSONDecodeError:
                pass
    return None


def idea_id(drug: str, statement: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", drug.lower()).strip("-")
    digest = hashlib.sha256(statement.lower().encode("utf-8")).hexdigest()[:10]
    return f"idea:{slug}:{digest}"


def fallback_ideas(drug: str, sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ideas = []
    for source in sources:
        text = source["text"]
        if source["source_class"] == "catalog_assertion":
            statement = f"Catalog {source['source_field']} reports: {text}"
            kind = "administration" if source["source_field"] == "dosage" else "catalog-claim"
        else:
            statement = source.get("summary_text") or text
            kind = "transcript-report"
        ideas.append({"idea_id": idea_id(drug, statement), "statement": statement, "idea_type": kind, "outcomes": [], "mechanisms_mentioned": [], "related_substances": [], "source_ids": [source["source_id"]], "research_question": f"What external evidence supports, qualifies, or contradicts this reported relationship involving {drug}?"})
    return ideas[:20]


def direct_excerpt(text: str, drug: str, limit: int = 700) -> str:
    """Keep a transcript claim usable as a retrieval query without copying a passage."""
    normalized = " ".join(text.split())
    match = re.search(re.escape(drug), normalized, flags=re.IGNORECASE)
    if not match:
        return normalized[:limit]
    start = max(0, match.start() - limit // 2)
    end = min(len(normalized), match.end() + limit // 2)
    excerpt = normalized[start:end].strip()
    return ("..." if start else "") + excerpt + ("..." if end < len(normalized) else "")


def direct_research_question(drug: str, text: str) -> str:
    lowered = text.lower()
    if "igf-1" in lowered or "insulin-like growth factor" in lowered:
        return f"What controlled human evidence describes whether {drug} changes circulating IGF-1, including direction, magnitude, population, dose exposure, and consequences for GH/IGF-1 feedback?"
    if "mitochond" in lowered or "workout performance" in lowered or "muscle protein synthesis" in lowered:
        return f"What human evidence describes whether {drug} affects training performance, muscle protein synthesis, or mitochondrial adaptation, and how do population and dose exposure modify that finding?"
    if "insulin" in lowered or "glucose" in lowered or "gastric emptying" in lowered:
        return f"What human evidence describes {drug}'s effects on glucose handling, insulin sensitivity, or gastric emptying in the reported use context?"
    return f"What evidence supports, qualifies, or contradicts this reported relationship involving {drug}, and in which population?"


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract source-derived, researchable key ideas for one compound.")
    parser.add_argument("drug")
    parser.add_argument("--catalog-context", type=Path, required=True)
    parser.add_argument("--retrieval-context", type=Path, required=True)
    parser.add_argument("--ped-guide", type=Path, default=Path("PED.md"))
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    catalog = json.loads(args.catalog_context.read_text(encoding="utf-8"))
    retrieval = json.loads(args.retrieval_context.read_text(encoding="utf-8"))
    sources: list[dict[str, Any]] = []
    for field in IDEA_FIELDS:
        value = catalog.get(field)
        if value not in (None, "", []):
            text = ", ".join(str(item) for item in value) if isinstance(value, list) else str(value)
            sources.append({"source_id": f"catalog:{field}", "source_class": "catalog_assertion", "source_field": field, "text": text})
    for passage in retrieval.get("passages", []):
        sources.append({"source_id": passage["passage_id"], "source_class": "transcript_speaker_report" if passage.get("claim_mode") == "speaker-report" else "transcript_topic_summary", "source_field": None, "text": passage.get("text", ""), "summary_text": passage.get("summary_text"), "transcript_path": passage.get("transcript_path"), "transcript_sha256": passage.get("transcript_sha256"), "start_seconds": passage.get("start_seconds"), "end_seconds": passage.get("end_seconds")})
    compact = [{key: item.get(key) for key in ("source_id", "source_class", "source_field", "text", "summary_text")} for item in sources]
    prompt = f"""Extract up to 16 atomic research ideas about {args.drug} from the supplied source material.
These are hypotheses or reported practices to investigate, not established facts.
Use only source IDs provided. Include catalog mechanism, side-effects, and dosage fields when present. Treat every dose, route, timing, and protocol as reported source context, never as a recommendation.
Return JSON {{"ideas":[{{"statement":"...","idea_type":"effect|mechanism|side-effect|administration|interaction|reported-practice","outcomes":[],"mechanisms_mentioned":[],"related_substances":[],"source_ids":[],"research_question":"..."}}]}}.
Make research questions open-ended: ask what evidence exists, in which population, effect size, limitations, and mechanism. Do not claim the relationship is true.

PED CONTEXT:\n{args.ped_guide.read_text(encoding='utf-8')}

SOURCE MATERIAL:\n{json.dumps(compact, ensure_ascii=False)}"""
    result = parse_json(request(args.model, prompt))
    valid_ids = {item["source_id"] for item in sources}
    ideas = []
    if result:
        for item in result.get("ideas", []):
            refs = [source_id for source_id in item.get("source_ids", []) if source_id in valid_ids]
            statement = item.get("statement", "").strip()
            question = item.get("research_question", "").strip()
            if statement and question and refs:
                ideas.append({"idea_id": idea_id(args.drug, statement), "statement": statement, "idea_type": item.get("idea_type", "reported-practice"), "outcomes": item.get("outcomes", []), "mechanisms_mentioned": item.get("mechanisms_mentioned", []), "related_substances": item.get("related_substances", []), "source_ids": refs, "research_question": question})
    if not ideas:
        ideas = fallback_ideas(args.drug, sources)
    # Preserve every direct catalog assertion and speaker report about the
    # compound. Small extraction models otherwise discard source claims while
    # choosing only a few broad themes.
    covered_ids = {source_id for idea in ideas for source_id in idea["source_ids"]}
    needle = args.drug.lower()
    for source in sources:
        is_direct = source["source_class"] == "catalog_assertion" or (
            source["source_class"] == "transcript_speaker_report" and needle in source["text"].lower()
        )
        if not is_direct or source["source_id"] in covered_ids:
            continue
        text = direct_excerpt(source["text"], args.drug) if source["source_class"] == "transcript_speaker_report" else source["text"]
        statement = f"Reported {source['source_field'] or 'PED observation'} for {args.drug}: {text}"
        kind = "administration" if source["source_field"] == "dosage" else "reported-practice"
        ideas.append({"idea_id": idea_id(args.drug, statement), "statement": statement, "idea_type": kind, "outcomes": [], "mechanisms_mentioned": [], "related_substances": [], "source_ids": [source["source_id"]], "research_question": direct_research_question(args.drug, source["text"])})
        covered_ids.add(source["source_id"])
    slug = re.sub(r"[^a-z0-9]+", "-", args.drug.lower()).strip("-")
    output = args.output or Path("drafts/evidence") / slug / "source-ideas.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"schema_version": 1, "generated_at": datetime.now(UTC).isoformat(), "drug": args.drug, "model": args.model, "catalog_context": str(args.catalog_context), "retrieval_context": str(args.retrieval_context), "sources": sources, "ideas": ideas}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[done] {len(ideas)} source-derived ideas: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

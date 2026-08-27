#!/usr/bin/env python3
"""Create vendor-neutral drafting jobs from raw_data.txt compound records."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


ALLOWED = {"id", "name", "slug", "aliases", "attributes", "category", "subcategory", "form", "variantOf", "use", "mechanism", "dosage", "sideEffects", "notes"}


def parse_values(path: Path) -> list[Any]:
    text = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    values = []
    offset = 0
    while offset < len(text):
        while offset < len(text) and text[offset].isspace():
            offset += 1
        if offset == len(text):
            break
        value, offset = decoder.raw_decode(text, offset)
        values.append(value)
    if len(values) != 3:
        raise ValueError(f"Expected 3 JSON values, found {len(values)}")
    return values


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch draft compounds from raw_data.txt.")
    parser.add_argument("--input", type=Path, default=Path("raw_data.txt"))
    parser.add_argument("--slug", action="append", default=[], help="Only process this raw compound slug; repeatable.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model", default="qwen3.5:2b")
    parser.add_argument("--skip-evidence", action="store_true", help="Skip source-idea extraction, literature retrieval, and evidence screening.")
    parser.add_argument("--idea-model", default="qwen3.5:9b")
    parser.add_argument("--medical-model", default="medgemma:4b")
    parser.add_argument("--draft-model", default="medgemma:4b", help="Model used to write the clinician/researcher report.")
    parser.add_argument("--section-output-tokens", type=int, default=700, help="Maximum tokens generated for each report section.")
    parser.add_argument("--evidence-limit", type=int, default=12, help="Candidates screened per compound after idea retrieval.")
    args = parser.parse_args()
    compounds, _stacks, categories = parse_values(args.input)
    if not isinstance(compounds, list) or not isinstance(categories, list):
        raise SystemExit("Expected compound and category arrays")
    wanted = set(args.slug)
    jobs = [item for item in compounds if isinstance(item, dict) and (not wanted or item.get("slug") in wanted)]
    if args.limit is not None:
        jobs = jobs[:args.limit]
    for compound in jobs:
        context = {key: compound[key] for key in ALLOWED if key in compound and compound[key] not in (None, "", [])}
        context["known_categories"] = categories
        slug = compound["slug"]
        context_path = Path("drafts/catalog-context") / f"{slug}.json"
        write_json(context_path, context)
        retrieval = Path("drafts/retrieval") / f"{slug}.json"
        evidence_dir = Path("drafts/evidence") / slug
        ideas = evidence_dir / "source-ideas.json"
        candidates = evidence_dir / "candidates-by-idea.json"
        claim_bank = evidence_dir / "claim-bank.json"
        commands = [
            [sys.executable, "retrieve_context.py", compound["name"], "--output", str(retrieval), "--model", args.idea_model],
        ]
        draft_command = [sys.executable, "generate_drug_drafts.py", compound["name"], "--model", args.draft_model, "--context-window", "65536", "--section-output-tokens", str(args.section_output_tokens), "--retrieval-context", str(retrieval), "--catalog-context", str(context_path), "--output-slug", slug]
        if not args.skip_evidence:
            commands.extend([
                [sys.executable, "extract_key_ideas.py", compound["name"], "--catalog-context", str(context_path), "--retrieval-context", str(retrieval), "--model", args.idea_model, "--output", str(ideas)],
                [sys.executable, "retrieve_idea_evidence.py", str(ideas), "--model", args.idea_model],
                [sys.executable, "screen_evidence.py", str(candidates), "--source-ideas", str(ideas), "--model", args.medical_model, "--limit", str(args.evidence_limit)],
            ])
            draft_command.extend(["--claim-bank", str(claim_bank), "--idea-candidates", str(candidates)])
        commands.append(draft_command)
        for alias in compound.get("aliases", []):
            if isinstance(alias, str) and alias:
                commands[0].extend(["--alias", alias])
                draft_command.extend(["--alias", alias])
        print(f"[compound] {slug}")
        if args.dry_run:
            continue
        for command in commands:
            result = subprocess.run(command, check=False)
            if result.returncode:
                print(f"[failed] {slug}", file=sys.stderr)
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

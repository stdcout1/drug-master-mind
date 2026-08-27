#!/usr/bin/env python3
"""Hydrate only PMC/Europe PMC open-access full text for evidence screening."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


USER_AGENT = "drug-master-mind-evidence-survey/1.0"


def fetch_xml(cache_dir: Path, url: str) -> str:
    key = hashlib.sha256(url.encode()).hexdigest()
    cache_path = cache_dir / f"{key}.xml"
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/xml"})
    with urllib.request.urlopen(request, timeout=90) as response:
        text = response.read().decode("utf-8")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(text, encoding="utf-8")
    time.sleep(0.2)
    return text


def passages(xml_text: str, maximum: int) -> list[dict[str, str]]:
    root = ET.fromstring(xml_text)
    result = []
    for index, node in enumerate(root.findall(".//body//p"), start=1):
        text = " ".join(" ".join(node.itertext()).split())
        if len(text) >= 80:
            result.append({"passage_id": f"p{index}", "text": text[:maximum]})
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Download PMC/Europe PMC open-access XML only.")
    parser.add_argument("candidates", type=Path)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--passage-chars", type=int, default=3500)
    parser.add_argument("--cache-dir", type=Path, default=Path("evidence-cache/fulltext"))
    args = parser.parse_args()
    survey = json.loads(args.candidates.read_text(encoding="utf-8"))
    documents: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for record in survey["records"]:
        if len(documents) >= args.limit:
            break
        pmcid = record.get("pmcid")
        if not pmcid:
            continue
        url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
        try:
            extracted = passages(fetch_xml(args.cache_dir, url), args.passage_chars)
            if extracted:
                documents.append({"paper_id": record.get("pmid") or record.get("doi") or pmcid, "pmid": record.get("pmid"), "pmcid": pmcid, "doi": record.get("doi"), "title": record["title"], "source_url": url, "passages": extracted})
        except Exception as exc:
            errors.append({"pmcid": pmcid, "error": str(exc)})
    output = {"schema_version": 1, "drug": survey["drug"], "candidate_file": str(args.candidates), "fulltext_policy": "PMC/Europe PMC open-access XML only", "document_count": len(documents), "documents": documents, "errors": errors}
    path = args.candidates.with_name("open-access-fulltext.json")
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[done] {len(documents)} full-text documents: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

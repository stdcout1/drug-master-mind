#!/usr/bin/env python3
"""Build a cached, multi-source literature survey for one compound."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


USER_AGENT = "drug-master-mind-evidence-survey/1.0"


def fetch_json(url: str) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=45) as response:
        return json.loads(response.read().decode("utf-8"))


def cache_fetch(cache: Path, url: str) -> dict[str, Any]:
    key = hashlib.sha256(url.encode()).hexdigest()
    path = cache / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    value = fetch_json(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
    time.sleep(0.15)
    return value


def title_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def normalize_doi(value: str | None) -> str | None:
    if not value:
        return None
    return value.lower().replace("https://doi.org/", "").replace("doi:", "").strip()


def pubmed(query: str, limit: int, cache: Path) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode({"db": "pubmed", "term": query, "retmode": "json", "retmax": limit, "sort": "relevance"})
    ids = cache_fetch(cache, f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{params}").get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []
    xml = urllib.request.urlopen(urllib.request.Request("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?" + urllib.parse.urlencode({"db": "pubmed", "id": ",".join(ids), "retmode": "xml"}), headers={"User-Agent": USER_AGENT}), timeout=45).read().decode("utf-8")
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml)
    records = []
    for article in root.findall(".//PubmedArticle"):
        pmid = article.findtext(".//PMID") or ""
        title = " ".join(article.findtext(".//ArticleTitle", default="").split())
        abstract = " ".join(" ".join(node.itertext()) for node in article.findall(".//Abstract/AbstractText"))
        doi = next((node.text for node in article.findall(".//ArticleId") if node.attrib.get("IdType") == "doi"), None)
        if title:
            records.append({"sources": [{"source": "pubmed", "source_id": pmid}], "pmid": pmid or None, "pmcid": None, "doi": normalize_doi(doi), "title": title, "abstract": abstract, "year": article.findtext(".//PubDate/Year"), "journal": article.findtext(".//Journal/Title"), "open_access_url": None})
    return records


def europe_pmc(query: str, limit: int, cache: Path) -> list[dict[str, Any]]:
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode({"query": query, "format": "json", "pageSize": limit, "resultType": "core"})
    data = cache_fetch(cache, url)
    records = []
    for item in data.get("resultList", {}).get("result", []):
        title = item.get("title") or ""
        if title:
            pmcid = item.get("pmcid")
            records.append({"sources": [{"source": "europepmc", "source_id": item.get("id", "")}], "pmid": item.get("pmid"), "pmcid": pmcid, "doi": normalize_doi(item.get("doi")), "title": title, "abstract": item.get("abstractText", ""), "year": item.get("pubYear"), "journal": item.get("journalTitle"), "open_access_url": f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML" if pmcid and item.get("isOpenAccess") == "Y" else None})
    return records


def semantic_scholar(query: str, limit: int, cache: Path) -> list[dict[str, Any]]:
    url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode({"query": query, "limit": limit, "fields": "title,abstract,year,externalIds,venue,openAccessPdf"})
    try:
        data = cache_fetch(cache, url)
    except Exception:
        return []
    records = []
    for item in data.get("data", []):
        title = item.get("title") or ""
        if title:
            ids = item.get("externalIds") or {}
            records.append({"sources": [{"source": "semantic_scholar", "source_id": item.get("paperId", "")}], "pmid": ids.get("PubMed"), "pmcid": ids.get("PubMedCentral"), "doi": normalize_doi(ids.get("DOI")), "title": title, "abstract": item.get("abstract") or "", "year": item.get("year"), "journal": item.get("venue"), "open_access_url": (item.get("openAccessPdf") or {}).get("url")})
    return records


def deduplicate(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for record in records:
        key = record.get("doi") or record.get("pmid") or record.get("pmcid") or title_key(record["title"])
        prior = merged.get(key)
        if prior is None:
            merged[key] = record
            continue
        prior["sources"].extend(record["sources"])
        prior["search_domains"] = list(dict.fromkeys(prior.get("search_domains", []) + record.get("search_domains", [])))
        prior["retrieval_queries"] = list(dict.fromkeys(prior.get("retrieval_queries", []) + record.get("retrieval_queries", [])))
        prior["idea_ids"] = list(dict.fromkeys(prior.get("idea_ids", []) + record.get("idea_ids", [])))
        for field in ("pmid", "pmcid", "doi", "abstract", "year", "journal", "open_access_url"):
            if not prior.get(field) and record.get(field):
                prior[field] = record[field]
    return list(merged.values())


def rank(query: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
    for record in records:
        text = (record["title"] + " " + record.get("abstract", "")).lower()
        record["lexical_score"] = sum(token in text for token in tokens) / max(1, len(tokens))
    return sorted(records, key=lambda item: item["lexical_score"], reverse=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Survey PubMed, Europe PMC, and Semantic Scholar.")
    parser.add_argument("drug")
    parser.add_argument("--alias", action="append", default=[])
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, default=Path("drafts/evidence"))
    parser.add_argument("--cache-dir", type=Path, default=Path("evidence-cache"))
    parser.add_argument("--per-domain", type=int, default=8, help="Deduplicated candidates retained from each PED domain.")
    args = parser.parse_args()
    domains = {
        "general": [f'"{args.drug}" review', f'"{args.drug}" pharmacology', f'"{args.drug}" adverse effects'],
        "gh-igf1-signaling": [f'"{args.drug}" AND "IGF-1"', f'"{args.drug}" AND "IGF-I"', f'"{args.drug}" AND "insulin-like growth factor 1"', f'"{args.drug}" AND "IGF-1" AND humans', f'"{args.drug}" AND "IGF-1" AND healthy', f'"{args.drug}" AND "IGF-1" AND men', f'"{args.drug}" AND "IGF-1" AND "skeletal muscle"', f'"{args.drug}" AND ("growth hormone" OR GH) AND ("IGF-1" OR "insulin-like growth factor")', f'"{args.drug}" AND ("IGFBP-1" OR "IGFBP-3" OR "somatotropic axis")'],
        "anabolic-androgenic-signaling": [f'"{args.drug}" AND (testosterone OR androgen OR estradiol OR SHBG)'],
        "strength-training-recovery": [f'"{args.drug}" AND ("skeletal muscle" OR hypertrophy OR "muscle protein synthesis" OR "lean mass")'],
        "exercise-adaptation": [f'"{args.drug}" AND (exercise OR "resistance training" OR "exercise adaptation" OR strength OR VO2max)'],
        "body-composition-and-appearance": [f'"{args.drug}" AND ("body composition" OR "fat mass" OR "lean mass" OR weight loss)'],
        "cardiometabolic-markers": [f'"{args.drug}" AND ("insulin sensitivity" OR glucose OR HbA1c OR lipid OR cholesterol OR triglyceride OR "blood pressure")'],
        "hematology-containment": [f'"{args.drug}" AND (hematocrit OR hemoglobin OR erythropoiesis OR "red blood cell")'],
        "organ-marker-recovery": [f'"{args.drug}" AND (liver OR hepatic OR kidney OR renal OR creatinine OR albuminuria)'],
        "fertility-and-sexual-function": [f'"{args.drug}" AND (fertility OR reproductive OR semen OR libido OR "sexual function")'],
        "mechanism-discovery": [f'"{args.drug}" AND (AMPK OR mTOR OR "complex I" OR GDF15 OR GLP-1)'],
        "sleep-cognition": [f'"{args.drug}" AND (sleep OR cognition OR mood OR fatigue)'],
    }
    for alias in args.alias:
        domains["general"].append(f'"{alias}"')
    candidates = []
    domain_queries = []
    for domain, queries in domains.items():
        for query in queries:
            domain_queries.append({"domain": domain, "query": query})
            found = pubmed(query, args.limit, args.cache_dir) + europe_pmc(query, args.limit, args.cache_dir) + semantic_scholar(query, args.limit, args.cache_dir)
            for record in found:
                record["search_domains"] = [domain]
                record["retrieval_queries"] = [query]
            candidates.extend(found)
    records = rank(args.drug, deduplicate(candidates))
    selected: dict[str, dict[str, Any]] = {}
    coverage = {}
    for domain in domains:
        domain_records = [record for record in records if domain in record.get("search_domains", [])]
        coverage[domain] = {"queries": [item["query"] for item in domain_queries if item["domain"] == domain], "candidate_count": len(domain_records), "selected_count": min(args.per_domain, len(domain_records))}
        domain_terms = " ".join(coverage[domain]["queries"])
        for record in rank(domain_terms, domain_records)[:args.per_domain]:
            selected[record.get("doi") or record.get("pmid") or record.get("pmcid") or title_key(record["title"])] = record
    selected_records = sorted(selected.values(), key=lambda item: item["lexical_score"], reverse=True)
    slug = re.sub(r"[^a-z0-9]+", "-", args.drug.lower()).strip("-")
    output = {"schema_version": 2, "generated_at": datetime.now(UTC).isoformat(), "drug": args.drug, "aliases": args.alias, "query_strategy": "fixed PED-domain coverage; terms discover papers rather than assert effects", "search_domains": coverage, "candidate_count": len(candidates), "deduplicated_count": len(records), "selected_count": len(selected_records), "ranking": "lexical ranking within each PED domain; SPECTER2 adapter pending", "records": selected_records}
    path = args.output_dir / slug / "candidates.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[done] {len(candidates)} candidates, {len(records)} deduplicated, {len(selected_records)} domain-diversified: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

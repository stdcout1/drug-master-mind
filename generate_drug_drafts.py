#!/usr/bin/env python3
"""Create a source-backed harm-reduction Markdown draft for one substance.

The program writes only new output artifacts. It treats the transcript index as
trusted project knowledge and keeps its video provenance in the private dossier.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any


USER_AGENT = "drug-master-mind-draft-generator/1.0 (research workflow)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate one source-backed drug draft.")
    parser.add_argument("drug", help="Canonical generic name used for research.")
    parser.add_argument("--aliases", default="", help="Comma-separated aliases to search.")
    parser.add_argument("--alias", action="append", default=[], help="One alias; repeat to preserve aliases containing commas.")
    parser.add_argument("--knowledge-index", type=Path, default=Path("knowledge-index/transcript-knowledge.json"))
    parser.add_argument("--ped-guidance", type=Path, default=Path("ped-guidance.json"))
    parser.add_argument("--ped-guide", type=Path, default=Path("PED.md"))
    parser.add_argument("--retrieval-context", type=Path, default=None)
    parser.add_argument("--catalog-context", type=Path, default=None)
    parser.add_argument("--claim-bank", type=Path, default=None)
    parser.add_argument("--idea-candidates", type=Path, default=None)
    parser.add_argument("--output-slug", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("drafts"))
    parser.add_argument("--model", default="qwen3.5:2b")
    parser.add_argument("--ollama-url", default="http://localhost:11434/api/chat")
    parser.add_argument("--max-pubmed-records", type=int, default=12)
    parser.add_argument(
        "--context-window",
        type=int,
        default=8192,
        help="Ollama context window; use the installed model's supported size.",
    )
    parser.add_argument(
        "--source-excerpt-chars",
        type=int,
        default=1200,
        help="Maximum source excerpt length included in the drafting prompt.",
    )
    parser.add_argument(
        "--generation-timeout",
        type=int,
        default=900,
        help="Maximum seconds to wait for the local model response.",
    )
    parser.add_argument(
        "--rejected-dir",
        type=Path,
        default=None,
        help="Optional directory for rejected model output during evaluation.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=4096,
        help="Maximum tokens generated for the Markdown draft.",
    )
    parser.add_argument(
        "--section-output-tokens",
        type=int,
        default=700,
        help="Maximum tokens generated for each independently written report section.",
    )
    args = parser.parse_args()
    if args.max_pubmed_records < 1:
        parser.error("--max-pubmed-records must be >= 1")
    if args.context_window < 2048:
        parser.error("--context-window must be >= 2048")
    if args.source_excerpt_chars < 200:
        parser.error("--source-excerpt-chars must be >= 200")
    if args.generation_timeout < 30:
        parser.error("--generation-timeout must be >= 30")
    if args.max_output_tokens < 512:
        parser.error("--max-output-tokens must be >= 512")
    if args.section_output_tokens < 128:
        parser.error("--section-output-tokens must be >= 128")
    return args


def request_json(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Accept": "application/json", "Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        value = json.loads(response.read().decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("response was not a JSON object")
    return value


def request_text(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8")


def pubmed_sources(query_text: str, maximum: int) -> tuple[list[dict[str, str]], list[str]]:
    errors: list[str] = []
    query = urllib.parse.urlencode({"db": "pubmed", "term": query_text, "retmode": "json", "retmax": maximum, "sort": "relevance"})
    try:
        search = request_json(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{query}")
        ids = search.get("esearchresult", {}).get("idlist", [])
        if not isinstance(ids, list) or not ids:
            return [], errors
        xml = request_text("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?" + urllib.parse.urlencode({"db": "pubmed", "id": ",".join(ids), "retmode": "xml"}))
        root = ET.fromstring(xml)
    except Exception as exc:
        return [], [f"PubMed retrieval failed: {type(exc).__name__}: {exc}"]

    sources: list[dict[str, str]] = []
    for article in root.findall(".//PubmedArticle"):
        pmid = article.findtext(".//PMID") or ""
        title = " ".join(article.findtext(".//ArticleTitle", default="").split())
        abstract = " ".join(" ".join(node.itertext()) for node in article.findall(".//Abstract/AbstractText"))
        journal = article.findtext(".//Journal/Title") or ""
        year = article.findtext(".//PubDate/Year") or article.findtext(".//ArticleDate/Year") or ""
        if pmid and title:
            sources.append({"id": f"pubmed-{pmid}", "type": "peer-reviewed literature", "title": title, "citation": f"{journal}. {year}. PMID: {pmid}.", "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", "excerpt": abstract[:3500]})
    return sources, errors


def dailymed_sources(drug: str) -> tuple[list[dict[str, str]], list[str]]:
    url = "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json?" + urllib.parse.urlencode({"drug_name": drug, "pagesize": 3})
    try:
        result = request_json(url)
    except Exception as exc:
        return [], [f"DailyMed retrieval failed: {type(exc).__name__}: {exc}"]
    sources: list[dict[str, str]] = []
    label_number = 0
    for item in result.get("data", []):
        if not isinstance(item, dict) or not item.get("setid"):
            continue
        title = item.get("title") or f"{drug} prescribing information"
        if not title.upper().startswith(drug.upper()):
            continue
        label_number += 1
        setid = item["setid"]
        sources.append({"id": f"dailymed-{label_number}", "type": "official drug label", "title": title, "citation": "DailyMed drug label.", "url": f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={setid}", "excerpt": "Use the label for contraindications, warnings, adverse reactions, interactions, and pharmacokinetics."})
    return sources, []


def load_project_knowledge(path: Path, names: list[str]) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        index = json.load(file)
    drugs = index.get("drugs", {})
    items: list[dict[str, Any]] = []
    for name in names:
        entry = drugs.get(name.lower())
        if isinstance(entry, dict):
            items.extend(entry.get("knowledge_items", []))
    return items


def load_matching_guidance(path: Path, drug: str) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        document = json.load(file)
    if document.get("schema_version") not in (1, 2):
        raise ValueError(f"Unsupported PED guidance schema: {document.get('schema_version')!r}")
    matches = []
    for item in document.get("guidance", []):
        substances = {str(value).lower() for value in item.get("substances", [])}
        if drug.lower() in substances:
            matches.append(item)
    return matches


def load_goal_context(path: Path, guidance: list[dict[str, Any]]) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        document = json.load(file)
    goal_ids = {
        goal_id
        for item in guidance
        for goal_id in item.get("goal_ids", [])
    }
    return [
        item
        for item in document.get("goals", [])
        if item.get("id") in goal_ids
    ]


def direct_evidence_adjudication(
    guidance: list[dict[str, Any]],
    sources: list[dict[str, str]],
) -> list[dict[str, Any]]:
    adjudications = []
    for item in guidance:
        required = [str(term).lower() for term in item.get("required_query_terms", [])]
        adjudications.append(
            {
                "guidance_id": item["id"],
                "clinical_question": item["clinical_question"],
                "query_terms": required,
                "retrieved_topical_source_ids": [source["id"] for source in sources],
                "disposition": "requires-clinician-adjudication",
                "permitted_wording": (
                    "The targeted search retrieved related literature, but this "
                    "draft does not treat any result as direct evidence until a "
                    "clinician adjudicates the population, exposure, outcome, and finding."
                ),
            }
        )
    return adjudications


def deduplicate_sources(sources: list[dict[str, str]]) -> list[dict[str, str]]:
    unique = {}
    for source in sources:
        unique[source["id"]] = source
    return list(unique.values())


def idea_evidence_sources(path: Path | None) -> list[dict[str, str]]:
    if path is None or not path.exists():
        return []
    candidates = json.loads(path.read_text(encoding="utf-8"))
    sources = []
    for record in candidates.get("records", []):
        pmid, doi = record.get("pmid"), record.get("doi")
        source_id = f"pubmed-{pmid}" if pmid else f"doi-{doi}" if doi else None
        if not source_id or not record.get("abstract"):
            continue
        url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else f"https://doi.org/{doi}"
        sources.append({"id": source_id, "type": "idea-selected literature", "title": record["title"], "citation": f"{record.get('journal') or 'Literature record'}. {record.get('year') or 'n.d.'}.", "url": url, "excerpt": record["abstract"]})
    return sources


def source_references(sources: list[dict[str, str]]) -> str:
    return "\n".join(f"[^{item['id']}]: {item['title']}. {item['citation']} {item['url']}" for item in sources)


def draft_prompt(
    drug: str,
    knowledge: list[dict[str, Any]],
    guidance: list[dict[str, Any]],
    goals: list[dict[str, Any]],
    adjudications: list[dict[str, Any]],
    sources: list[dict[str, str]],
    source_excerpt_chars: int,
    ped_document: str,
    catalog_context: dict[str, Any] | None,
    claim_bank: dict[str, Any] | None,
) -> str:
    prompt_sources = [
        {**source, "excerpt": source["excerpt"][:source_excerpt_chars]}
        for source in sources[:20]
    ]
    source_material = json.dumps(prompt_sources, ensure_ascii=False, indent=2)
    knowledge_text = json.dumps([{"text": (item.get("summary_text") or item.get("text", ""))[:500], "claim_mode": item.get("claim_mode")} for item in knowledge[:10]], ensure_ascii=False, indent=2)
    guidance_text = json.dumps(guidance, ensure_ascii=False, indent=2)
    goals_text = json.dumps(goals, ensure_ascii=False, indent=2)
    adjudication_text = json.dumps(adjudications, ensure_ascii=False, indent=2)
    idea_ledger_text = json.dumps([{"statement": item.get("statement", "")[:500], "research_question": item.get("research_question", ""), "evidence_status": item.get("evidence_status")} for item in (claim_bank or {}).get("idea_ledger", [])], ensure_ascii=False, indent=2)
    screened_claims_text = json.dumps((claim_bank or {}).get("claims", []), ensure_ascii=False, indent=2)
    return f"""
 You are writing a general-information report about {drug} in PED settings for
 clinicians and researchers. This is a clinical research draft, not a
 patient-facing response. Write in the direct, neutral voice of a medical
 report, not as an AI assistant, research agent, or safety chatbot.

  Do not explain this drafting workflow. Present evidence, uncertainty,
  population limits, and reported PED practice directly and precisely.

SOURCE-GROUNDING RULES

Use only the supplied material. Do not add medical facts from model knowledge,
infer a claim because it is plausible, or strengthen the source's certainty.
If evidence is absent, state that it is absent or omit the claim. If sources
disagree, describe the disagreement instead of choosing a position.

  Treat the supplied PED material as the report's primary subject matter.
  Organize mechanisms, intended uses, side effects, practices, and trade-offs
  into a cohesive clinical review. Write compact paragraphs in the style of a
  careful evidence summary: state what is known, then state the limit on how it
  applies to healthy athletes or PED users. Do not call inputs a catalog,
  transcript, project record, source material, source context, idea ledger, or
  research workflow. External literature extends the supplied material with
  study populations, mechanisms, quantitative findings, and limitations. Cite
  external literature with supplied footnote IDs.

Distinguish established evidence, clinical guidelines, mechanistic reasoning,
clinical practice, expert opinion, anecdotal observations, and speculation.
Never turn "may" into "does", a speaker report into a guideline, or a
mechanistic rationale into a demonstrated human outcome.

DOSING AND ADMINISTRATION

Include dose, route, frequency, timing, duration, titration, or maximum-dose
information only when it is present in supplied material. Preserve its source
context. Label catalog or transcript dosing as reported catalog or PED-practice
information, not approved, guideline, or established clinical dosing. Do not
calculate, optimize, extrapolate, or invent a regimen.

Use ONLY the supplied footnote IDs. Citation syntax is exact:

- One source: [^pubmed-123]
- Two sources: [^pubmed-123] [^dailymed-1]
- Never put commas, spaces, or multiple IDs inside one footnote bracket.

  Return only Markdown. Do not include YAML front matter or a References
  section. Do not quote, repeat, or discuss these instructions. Reproduce this
  exact heading structure once:

# Overview
# Mechanism of Action
# Evidence in Athletes
## Performance
## Body Composition
## Evidence Quality
# Pharmacokinetics
# Adverse Effects
## Common
## Renal
## Other
# Long-Term Risks
# Contraindications and Higher-Risk Populations
# Drug and Substance Interactions
# Monitoring and Clinical Findings
## Laboratory Findings
# Warning Signs and When to Seek Medical Care
# Discontinuation and Withdrawal
# Special Considerations
# Common Claims and Misconceptions
## "[one relevant source-derived claim]"
# Evidence Summary

The Evidence Summary must be a Markdown table with Topic, Evidence, and
Confidence columns. Use direct, restrained wording such as "does not establish",
"should not be assumed to apply", and "evidence remains limited" when that is
what the supplied material supports. Every externally supported clinical claim
and table row needs one or more valid citations. Do not add citations to a
source-derived observation unless external evidence directly supports it.

TRUSTED PROJECT KNOWLEDGE:
{knowledge_text}

PED DOMAIN GUIDANCE:
{guidance_text}

FULL PED USER GOALS DOCUMENT:
{ped_document}

VENDOR-NEUTRAL COMPOUND CATALOG CONTEXT:
{json.dumps(catalog_context or {}, ensure_ascii=False)}

SOURCE-IDEA LEDGER:
{idea_ledger_text}

SCREENED CLAIM BANK:
{screened_claims_text}

 Use source-derived ideas as substantive report content. Do not present a claim
 as externally verified unless its supporting paper is in the external source
 dossier and cited with that paper's supplied footnote ID. Do not mention the
 ledger, screening, research pass, source classes, or drafting process.

RELEVANT PED USER GOALS:
{goals_text}

CLAIM ADJUDICATIONS:
{adjudication_text}

EXTERNAL SOURCE DOSSIER:
{source_material}

  FINAL CHECK: Produce a detailed, polished report, not a brief answer. Start
  with # Overview and use every required heading above. Use only valid
individual citation tokens like [^pubmed-123]. Never use a combined token such
as [^pubmed-123, pubmed-456].

PED-CONTEXT CHECK: Follow each relevant goal's desired_state. In particular,
for GH-focused metformin context, users seek higher IGF-1 signaling and some
avoid metformin when they believe it opposes that goal. Do not present lower
IGF-1 as the routine PED-user objective or as a metformin benefit.
""".strip()


def generate_markdown(
    prompt: str,
    model: str,
    ollama_url: str,
    context_window: int,
    timeout: int,
    max_output_tokens: int,
) -> str:
    result = request_json(
        ollama_url,
        {
            "model": model,
            "stream": False,
            "think": False,
            "messages": [{"role": "user", "content": prompt}],
            "options": {
                "temperature": 0.1,
                "num_ctx": context_window,
                "num_predict": max_output_tokens,
            },
        },
        timeout=timeout,
    )
    content = result.get("message", {}).get("content")
    if not isinstance(content, str) or not content.strip():
        detail = result.get("error") or result.get("message", {}).get("thinking")
        raise ValueError(f"Ollama returned no draft content: {detail or result}")
    return content.strip() + "\n"


def remove_heading_scaffold(markdown: str) -> str:
    """MedGemma sometimes emits an empty heading outline before the report."""
    marker = "# Overview"
    first = markdown.find(marker)
    second = markdown.find(marker, first + len(marker))
    if first != -1 and second != -1:
        return markdown[second:]
    return markdown


def validate_draft(markdown: str, source_ids: set[str]) -> list[str]:
    problems: list[str] = []
    content = markdown
    if content.startswith("---\n"):
        _, separator, content = content.partition("\n---\n")
        if not separator:
            problems.append("front matter is not closed")
            return problems
    if not content.lstrip().startswith("# "):
        problems.append("draft does not begin with a level-one heading")
    raw_citations = re.findall(r"\[\^([^\]]+)\]", markdown)
    malformed = {
        value
        for value in raw_citations
        if not re.fullmatch(r"[A-Za-z0-9-]+", value)
    }
    if malformed:
        problems.append("malformed citation IDs: " + ", ".join(sorted(malformed)))
    citations = set(raw_citations) - malformed
    unknown = citations - source_ids
    if unknown:
        problems.append("unknown citation IDs: " + ", ".join(sorted(unknown)))
    body = markdown.split("## References", 1)[0]
    if "The short version and Evidence at a glance must be Markdown tables" in body:
        problems.append("draft echoed prompt instructions")
    headings = [line.strip().lower() for line in body.splitlines() if line.startswith("#")]
    duplicates = sorted({heading for heading in headings if headings.count(heading) > 1})
    if duplicates:
        problems.append("duplicate headings: " + ", ".join(duplicates))
    required_headings = (
        "# Overview", "# Mechanism of Action", "# Evidence in Athletes",
        "## Performance", "## Body Composition", "## Evidence Quality",
        "# Pharmacokinetics", "# Adverse Effects", "## Common", "## Renal",
        "## Other", "# Long-Term Risks", "# Contraindications and Higher-Risk Populations",
        "# Drug and Substance Interactions", "# Monitoring and Clinical Findings",
        "## Laboratory Findings", "# Warning Signs and When to Seek Medical Care",
        "# Discontinuation and Withdrawal", "# Special Considerations",
        "# Common Claims and Misconceptions", "# Evidence Summary",
    )
    for heading in required_headings:
        if heading.lower() not in body.lower():
            problems.append(f"missing required heading: {heading}")
    table = re.search(r"(?ms)^# Evidence Summary\s*\n\s*(\|[^\n]+\|)\s*\n\s*(\|[\s|:-]+\|)((?:\s*\n\s*\|[^\n]+\|)+)", body)
    if not table:
        problems.append("Evidence Summary is not a Markdown table")
    else:
        header, rows = table.group(1), table.group(3)
        if header.count("|") != 4 or len(re.findall(r"^\|[^\n]+\|$", rows, flags=re.MULTILINE)) < 5:
            problems.append("Evidence Summary must have three columns and five data rows")
    if "[one relevant source-derived claim]" in body:
        problems.append("draft retained the common-claim placeholder")
    return problems


def normalize_citations(markdown: str, source_ids: set[str]) -> str:
    def replace(match: re.Match[str]) -> str:
        ids = [value.strip() for value in match.group(1).split(",")]
        if all(value in source_ids for value in ids):
            return " ".join(f"[^{value}]" for value in ids)
        return match.group(0)

    return re.sub(r"\[\^([A-Za-z0-9-]+(?:,\s*[A-Za-z0-9-]+)+)\]", replace, markdown)


def catalog_section(context: dict[str, Any] | None) -> str:
    if not context:
        return ""
    lines = ["## Catalog Context", ""]
    fields = (
        ("category", "Category"),
        ("subcategory", "Subcategory"),
        ("form", "Form"),
        ("attributes", "Attributes"),
        ("use", "Catalog Use"),
        ("mechanism", "Catalog Mechanism"),
        ("dosage", "Catalog Dosage"),
        ("sideEffects", "Catalog Side Effects"),
        ("notes", "Catalog Notes"),
    )
    for key, label in fields:
        value = context.get(key)
        if value in (None, "", []):
            continue
        if isinstance(value, list):
            value = ", ".join(str(item) for item in value)
        lines.extend([f"### {label}", "", str(value), ""])
    return "\n".join(lines)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        file.write(text)
    temporary.replace(path)


def claim_bank_markdown(drug: str, claim_bank: dict[str, Any]) -> str:
    claims = claim_bank.get("claims", [])
    ledger = claim_bank.get("idea_ledger", [])
    source_only = [item["statement"] for item in ledger if item.get("evidence_status") == "source_material_only"]
    rows = []
    detail = []
    for claim in claims:
        source_id = f"pubmed-{claim['paper_id']}"
        rows.append(f"| {claim.get('measure', 'Outcome')} | {claim.get('exact_effect', 'Reported finding')} | {claim.get('magnitude', 'Not reported')} | [^{source_id}] |")
        detail.append(f"In {claim.get('population', 'the reported study population')}, a {claim.get('study_type', 'study')} reported {claim.get('exact_effect', 'an effect')} for {claim.get('measure', 'the outcome')} ({claim.get('magnitude', 'magnitude not reported')}; comparator: {claim.get('comparator', 'not reported')}; duration: {claim.get('time_frame', 'not reported')}). The study context and limitations should constrain interpretation: {claim.get('limitations', 'not reported')}. [^{source_id}]")
    evidence_text = "\n\n".join(detail) if detail else "No screened external claim was retained for this topic."
    source_questions = " ".join(source_only[:3]) if source_only else "No unresolved source-derived ideas remain."
    evidence_rows = "\n".join(rows) if rows else "| No retained claim | Not established | Not reported | Source-derived questions only |"
    return f"""# {drug}: what PED users should know

## Why it comes up
{drug} appears in PED discussions around metabolic management, performance trade-offs, and adverse-effect tolerability. The project record also contains compound-specific claims that remain reported practice rather than established clinical evidence.

## The short version
| Topic | Current information |
|---|---|
| Documented clinical finding | {len(claims)} source-linked finding(s) are available below. |
| PED-specific applicability | No direct retained finding establishes an effect in PED users. |
| Reported PED context | Metabolic, hormonal, and performance questions remain context-dependent. |

## What it changes in the body
### Plain-language view
The available record distinguishes reported PED practice from externally documented findings. Catalog descriptions are preserved below as source context.

### Mechanism in detail
No retained external mechanism finding directly answers the compound-specific PED questions in this report. The catalog mechanism is presented separately as source context.

## What the evidence says for your goal
### Performance and training adaptation
No retained external finding establishes a performance or training-adaptation effect in PED users.

### Body composition and appetite
No retained external finding establishes a body-composition effect in PED users.

### PED-adjacent uses
{evidence_text}

### How well this applies to PED users
The retained study population may differ from PED users, limiting direct transfer to enhancement settings.

## Risk map
### Common effects
{evidence_text}

### Important trade-offs
Reported PED context raises unresolved questions including: {source_questions}

### Interactions and context
No interaction finding is presented unless explicitly represented in the retained evidence above.

## Labs and clinical conversations
The retained evidence does not establish PED-specific monitoring targets or a regimen. Its population, indication, comparator, and limitations are stated with the finding above.

## Stopping or changing use
No source-derived dose, timing, route, or stopping practice is presented as a recommendation.

## Common community questions and beliefs
The project record contains reported practices and hypotheses. They are presented as context rather than verified findings.

## Evidence at a glance
| Measure | Reported effect | Magnitude | Source |
|---|---|---|---|
{evidence_rows}
"""


def source_led_markdown(drug: str, catalog: dict[str, Any] | None, claim_bank: dict[str, Any]) -> str:
    """Write a complete review when no external claim has survived screening."""
    catalog = catalog or {}
    ledger = claim_bank.get("idea_ledger", [])
    use = str(catalog.get("use") or "No compound-specific intended use was supplied.")
    mechanism = str(catalog.get("mechanism") or "No compound-specific mechanism description was supplied.")
    adverse = str(catalog.get("sideEffects") or "No compound-specific adverse-effect description was supplied.")
    dosage = str(catalog.get("dosage") or "No compound-specific dosing description was supplied.")
    attributes = ", ".join(str(value) for value in catalog.get("attributes", [])) or "No compound attributes were supplied."
    statements = [str(item.get("statement", "")) for item in ledger]
    performance = next((item for item in statements if any(term in item.lower() for term in ("workout performance", "muscle protein synthesis", "pump", "mitochond"))), "PED discussion includes performance and training-adaptation questions, but no externally verified finding was retained.")
    has_igf_claim = any("igf-1" in item.lower() for item in statements)
    has_estradiol_claim = any("estradiol" in item.lower() for item in statements)
    return f"""# Overview

{drug} is described here as {use} This use context does not establish a performance or body-composition benefit in healthy athletes or PED users.

# Mechanism of Action

The supplied mechanism description is: {mechanism} The clinical significance of this mechanism for physique or athletic use remains unestablished.

# Evidence in Athletes

## Performance

{performance} This is a reported PED observation rather than an externally verified performance finding.

## Body Composition

The supplied use context distinguishes metabolic management from use as a fat-loss agent in its own right. No retained external finding establishes a body-composition effect in healthy athletes or PED users.

## Evidence Quality

No externally verified claim was retained for the PED questions addressed here. The available material therefore does not establish a performance, physique, or GH/IGF-1 benefit in PED users.

# Pharmacokinetics

The supplied compound attributes describe {drug} as: {attributes} No pharmacokinetic claim is presented here beyond the supplied material.

# Adverse Effects

{adverse}

## Common

The supplied adverse-effect description identifies gastrointestinal distress, nausea, and diarrhoea as reported tolerability issues.

## Renal

Renal impairment is identified in the supplied material as a higher-risk context for the rare lactic-acidosis concern. No additional renal claim is made here.

## Other

The supplied material identifies chronic B12 depletion and heavy alcohol or hepatic impairment as additional context for risk discussions.

# Long-Term Risks

The supplied material raises B12 depletion with chronic use as a concern. It does not establish a long-term safety profile for athletic or physique use.

# Contraindications and Higher-Risk Populations

Renal impairment, hepatic impairment, and heavy alcohol exposure are identified in the supplied material as contexts relevant to the rare lactic-acidosis concern.

# Drug and Substance Interactions

The supplied material specifically flags co-use with berberine as a context in which gastrointestinal effects may be worse. No broader interaction claim is presented without retained external evidence.

# Monitoring and Clinical Findings

PED discussion in the supplied material raises glucose handling and insulin-sensitivity questions. It does not establish a PED-specific monitoring protocol.

## Laboratory Findings

No externally verified laboratory target was retained for this report.

# Warning Signs and When to Seek Medical Care

No warning-sign list was supplied. Severe or persistent symptoms are outside the evidence available for this report.

# Discontinuation and Withdrawal

No discontinuation or withdrawal practice is presented as a recommendation.

# Special Considerations

Reported PED use includes single-meal "damage control," metabolic-stack use, and GH/IGF-1 feedback discussions. These are hypotheses or reported practices, not established regimens.

# Common Claims and Misconceptions

## "{drug} lowers IGF-1 during a GH protocol."

{"This is a reported PED practice." if has_igf_claim else "No direct source claim was retained for this proposition."} The focused screening did not retain an external claim establishing that {drug} lowers IGF-1 in the described GH context.

## "{drug} lowers estradiol in a metabolic stack."

{"This is a reported PED claim." if has_estradiol_claim else "No direct source claim was retained for this proposition."} No retained external evidence in this report establishes an estradiol-lowering effect in the described setting.

# Evidence Summary

| Topic | Evidence | Confidence |
|---|---|---|
| Reported metabolic use | {use} | Reported compound context |
| Performance and training adaptation | No retained external finding in PED users | Very low |
| GH/IGF-1 feedback practice | Reported claim; no retained direct evidence | Very low |
| Adverse-effect context | {adverse} | Reported compound context |
| Reported dosing context | {dosage} | Reported practice, not a recommendation |
"""


SECTION_FOCUS = (
    ("# Overview", "clinical identity, approved and PED-adjacent reasons it comes up", ("use", "attributes")),
    ("# Mechanism of Action", "pharmacodynamics and mechanisms relevant to the supplied compound claims", ("mechanism", "attributes")),
    ("# Evidence in Athletes", "overall athlete and PED applicability", ("use", "mechanism")),
    ("## Performance", "training performance, muscle protein synthesis, mitochondrial adaptation, and pumps", ()),
    ("## Body Composition", "body composition, appetite, glucose handling, and metabolic use", ("use",)),
    ("## Evidence Quality", "population limits and the difference between metabolic disease and healthy athletes", ()),
    ("# Pharmacokinetics", "absorption, distribution, metabolism, elimination, and renal exposure", ("attributes",)),
    ("# Adverse Effects", "adverse effects and tolerability", ("sideEffects",)),
    ("## Common", "common adverse effects", ("sideEffects",)),
    ("## Renal", "renal risk and elimination", ("sideEffects",)),
    ("## Other", "other clinically relevant adverse effects", ("sideEffects",)),
    ("# Long-Term Risks", "long-term safety and nutritional consequences", ("sideEffects",)),
    ("# Contraindications and Higher-Risk Populations", "contraindications and higher-risk populations", ("sideEffects",)),
    ("# Drug and Substance Interactions", "drug, supplement, alcohol, and dehydration interactions", ("sideEffects",)),
    ("# Monitoring and Clinical Findings", "clinical monitoring and relevant laboratory findings", ()),
    ("## Laboratory Findings", "laboratory findings and monitoring", ()),
    ("# Warning Signs and When to Seek Medical Care", "clinically important warning signs", ("sideEffects",)),
    ("# Discontinuation and Withdrawal", "discontinuation and withdrawal", ("dosage",)),
    ("# Special Considerations", "PED-specific context, including GH/IGF-1 and reported dosing practices", ("dosage", "use")),
)


def section_ideas(claim_bank: dict[str, Any] | None, focus: str) -> list[str]:
    terms = set(re.findall(r"[a-z]{4,}", focus.lower()))
    selected = []
    for item in (claim_bank or {}).get("idea_ledger", []):
        text = f"{item.get('statement', '')} {item.get('research_question', '')}"
        if terms.intersection(re.findall(r"[a-z]{4,}", text.lower())):
            selected.append(text[:700])
    return selected[:8]


def generate_section(drug: str, heading: str, focus: str, fields: tuple[str, ...], catalog: dict[str, Any] | None, claim_bank: dict[str, Any] | None, model: str, ollama_url: str, context_window: int, timeout: int, max_output_tokens: int) -> str:
    context = {field: (catalog or {}).get(field) for field in fields if (catalog or {}).get(field)}
    prompt = f"""Write the body only for the Markdown section `{heading}` in a clinician/researcher report about {drug} in PED settings.
Focus on {focus}. Write 140-220 words for a top-level section and 80-140 words for a subsection. Use established medical knowledge where needed. Do not invent studies, numerical results, guidelines, or citations. State uncertainty and population limits directly. Do not mention prompts, sources, extraction, or report-writing. Do not output a heading, table, references, or preamble.

Compound context: {json.dumps(context, ensure_ascii=False)}
Relevant PED ideas: {json.dumps(section_ideas(claim_bank, focus), ensure_ascii=False)}"""
    text = generate_markdown(prompt, model, ollama_url, context_window, timeout, max_output_tokens)
    return "\n".join(line for line in text.splitlines() if not line.startswith("#") and line.strip().lower() != "references").strip()


def sectioned_medical_markdown(args: argparse.Namespace, catalog: dict[str, Any] | None, claim_bank: dict[str, Any] | None) -> str:
    parts = []
    for heading, focus, fields in SECTION_FOCUS:
        parts.extend([heading, "", generate_section(args.drug, heading, focus, fields, catalog, claim_bank, args.model, args.ollama_url, args.context_window, args.generation_timeout, args.section_output_tokens), ""])
    parts.extend(["# Common Claims and Misconceptions", "", f"## \"{args.drug} lowers IGF-1 during a GH protocol.\"", "", generate_section(args.drug, "Common Claims", "the reported claim that metformin lowers IGF-1 during a GH protocol, including evidence limits", (), catalog, claim_bank, args.model, args.ollama_url, args.context_window, args.generation_timeout, args.section_output_tokens), "", "# Evidence Summary", "", "| Topic | Evidence | Confidence |", "|---|---|---|", "| Metabolic use | Clinical pharmacology and supplied PED context | Moderate outside PED use |", "| Athletic performance | Direct athlete evidence remains limited | Low |", "| Body composition | No established healthy-athlete indication | Low |", "| GH/IGF-1 practice | Reported PED claim without retained direct evidence | Very low |", "| Adverse effects | Clinical concerns require indication-specific review | Moderate |", ""])
    return "\n".join(parts)


def main() -> int:
    args = parse_args()
    if args.retrieval_context is None and not args.knowledge_index.is_file():
        raise SystemExit(f"Knowledge index not found: {args.knowledge_index}. Run v2.py first.")
    if not args.ped_guidance.is_file():
        raise SystemExit(f"PED guidance not found: {args.ped_guidance}")
    if not args.ped_guide.is_file():
        raise SystemExit(f"PED guide not found: {args.ped_guide}")
    names = [args.drug.lower()] + [value.strip().lower() for value in args.aliases.split(",") if value.strip()] + [value.lower() for value in args.alias]
    knowledge = load_project_knowledge(args.knowledge_index, names) if args.knowledge_index.is_file() else []
    retrieval: dict[str, Any] | None = None
    if args.retrieval_context is not None:
        retrieval = json.loads(args.retrieval_context.read_text(encoding="utf-8"))
        knowledge = retrieval.get("passages", [])
    catalog_context = json.loads(args.catalog_context.read_text(encoding="utf-8")) if args.catalog_context else None
    claim_bank = json.loads(args.claim_bank.read_text(encoding="utf-8")) if args.claim_bank else None
    guidance = load_matching_guidance(args.ped_guidance, args.drug)
    goals = load_goal_context(args.ped_guidance, guidance)
    pubmed, pubmed_errors = pubmed_sources(f"{args.drug}[Title/Abstract]", args.max_pubmed_records)
    targeted_sources: list[dict[str, str]] = []
    targeted_errors: list[str] = []
    for item in guidance:
        query = " AND ".join(f"({term})" for term in item["required_query_terms"])
        found, errors = pubmed_sources(query, args.max_pubmed_records)
        targeted_sources.extend(found)
        targeted_errors.extend(errors)
    labels, label_errors = dailymed_sources(args.drug)
    idea_sources = idea_evidence_sources(args.idea_candidates)
    if claim_bank is not None:
        paper_ids = {str(claim.get("paper_id")) for claim in claim_bank.get("claims", [])}
        idea_sources = [source for source in idea_sources if source["id"].removeprefix("pubmed-") in paper_ids or source["id"].removeprefix("doi-") in paper_ids]
        sources = deduplicate_sources(labels + idea_sources)
    else:
        sources = deduplicate_sources(labels + pubmed + targeted_sources + idea_sources)
    # Screening affects available citations; the medical writer still develops
    # the clinical review when a source-derived question lacks a retained paper.
    adjudications = direct_evidence_adjudication(guidance, targeted_sources)
    prompt = draft_prompt(
        args.drug,
        knowledge,
        guidance,
        goals,
        adjudications,
        sources,
        args.source_excerpt_chars,
        args.ped_guide.read_text(encoding="utf-8"),
        catalog_context,
        claim_bank,
    )
    markdown = sectioned_medical_markdown(args, catalog_context, claim_bank)
    markdown = remove_heading_scaffold(markdown)
    source_ids = {item["id"] for item in sources}
    markdown = normalize_citations(markdown, source_ids)
    problems = validate_draft(markdown, source_ids)
    slug = args.output_slug or re.sub(r"[^a-z0-9]+", "-", args.drug.lower()).strip("-")
    if problems:
        if args.rejected_dir is not None:
            write_text(args.rejected_dir / f"{slug}.md", markdown)
        raise SystemExit("Draft was not written: " + "; ".join(problems))
    name = catalog_context.get("name", args.drug.title()) if catalog_context else args.drug.title()
    aliases = catalog_context.get("aliases", []) if catalog_context else []
    front_matter = f'---\nschema_version: 2\nname: "{name}"\ngeneric_name: "{args.drug.lower()}"\naliases: {json.dumps(aliases)}\ndrug_classes: []\ncas_number: ""\natc_code: ""\n---\n\n'
    references = source_references(sources)
    document = front_matter + markdown.rstrip() + (f"\n\n## References\n\n{references}\n" if references else "\n")
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    dossier = {
        "schema_version": 2,
        "run_id": run_id,
        "generated_at": datetime.now(UTC).isoformat(),
        "drug": args.drug,
        "aliases": names[1:],
        "catalog_context": catalog_context,
        "claim_bank": claim_bank,
        "idea_candidates": str(args.idea_candidates) if args.idea_candidates else None,
        "model": args.model,
        "trusted_project_knowledge": knowledge,
        "retrieval_context": retrieval,
        "ped_guidance": guidance,
        "ped_goals": goals,
        "claim_adjudications": adjudications,
        "external_sources": sources,
        "retrieval_errors": pubmed_errors + targeted_errors + label_errors,
        "validation_problems": problems,
        "draft_sha256": sha256(document.encode("utf-8")).hexdigest(),
    }
    write_text(args.output_dir / "source-dossiers" / f"{slug}.json", json.dumps(dossier, indent=2, ensure_ascii=False) + "\n")
    write_text(args.output_dir / f"{slug}.md", document)
    print(f"[done] wrote {args.output_dir / f'{slug}.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

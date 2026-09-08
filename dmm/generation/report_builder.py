"""Report assembly.

One section at a time, each with its own retrieval. There is no single call that
plans, searches, checks, organizes, and writes; each of those is a separate
model call with a separate job, and the artifacts between them are inspectable.

Per section:

    plan -> hybrid retrieval -> merge/dedupe -> coverage check
         -> additional retrieval -> rerank -> organize -> write

The Overview section runs first and its evidence digest is threaded forward as
drug context, so later planners know what compound they are searching for rather
than planning from the name alone.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Collection, Sequence

from dmm.config import Config, SectionSpec
from dmm.debug import DebugWriter, slugify
from dmm.generation.claim_check import ClaimRepairer, coverage_report
from dmm.generation.metadata import StructuredMetadata
from dmm.generation.metadata_extractor import MetadataExtractor
from dmm.generation.organizer import ContentOrganizer, Outline
from dmm.generation.prompts import hydration_summary
from dmm.generation.section_writer import (
    SectionWriter,
    WrittenSection,
    clean_section_markdown,
)
from dmm.models.embeddings import Embedder
from dmm.models.ollama_client import LocalLLM
from dmm.report_frontmatter import render as render_frontmatter
from dmm.retrieval.coverage import CoverageChecker, CoverageResult, evidence_digest
from dmm.retrieval.hybrid_retriever import Evidence, HybridRetriever, RetrievalRun, merge_runs
from dmm.retrieval.planner import RetrievalPlan, RetrievalPlanner
from dmm.retrieval.reranker import Reranker, summarize_reranking

# 4 added the structured metadata block: esters, reported human dosing, routes,
# forms, pharmacokinetic figures and monitoring markers. A schema-3 document
# simply has none of those keys.
#
# 5 fills the last two declared arrays -- `risk_domains` and `lab_interferences`
# -- and removes two that were never going to be filled. `reported_concentrations`
# and `source_disagreements` were declared in v4 and carried nothing, and a
# permanent empty placeholder promises a consumer a value nothing will supply.
#
# The bump is because removing a key is not what v4 promised: FORMAT.md 3 tells a
# consumer that the keys documented there are not renamed or repurposed across
# versions. Treating an always-empty array as never having been part of the
# contract would have been defensible and would have cost nothing; this costs one
# constant and a table row and is the honest description of what happened.
#
# 6 removes `lab_interferences` and adds two volume units to `DOSE_UNITS`.
#
# The removal is the mirror of v5's, and the reason is the opposite one. The two
# keys v5 dropped had no extractor at all; `lab_interferences` had a full one, a
# grounding rule and two vocabularies, and still did not earn its own retrieval
# objective and model call. It fired on two of the ten schema-5 reports on disk
# -- trenbolone and equipoise, both `{marker: estradiol, direction:
# unknown_direction}` -- and `unknown_direction` is the one member of its
# direction vocabulary that carries no information. Nor was it a grounding
# failure tuning could recover: the pass returned `[]` on masteron, omega-3,
# clomiphene and metformin, so the model proposed nothing and grounding never got
# to refuse anything. The corpus does not discuss assay interference. The fact
# was not lost -- it moved to the `endocrine.assay_interference` concern, where a
# risk-domain pass already runs and carries it for one call it was making anyway.
#
# The addition is the other half of the same bump, batched deliberately: a schema
# change costs one full regeneration, and two of them cost two. `mL` and `tbsp`
# let a compound the corpus doses by volume record a dose at all -- the omega-3
# run refused four -- and liquid is the ordinary form for most of the OTC shelf.
# A volume is never converted to a mass and never reaches `normalized`, because
# the concentration that would license the arithmetic is a separate fact usually
# absent from the passage.
#
# `dmm.report_frontmatter` reads 3, 4, 5 and 6, and carries unrecognised keys
# through, so a v4 report keeps its two dead keys and a v5 report keeps
# `lab_interferences`, and both stay readable until they are regenerated.
# Nothing has to be regenerated before a consumer works.
REPORT_SCHEMA_VERSION = 6


def _title_tokens(title: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9]+", title.strip().lower()))


def near_duplicate_titles(titles: Sequence[str], *, threshold: float = 0.6) -> int:
    """How many pairs of subsection titles are near-duplicates of each other.

    Token Jaccard over the whole report, counted in pairs rather than in excess
    occurrences, because there is no canonical member of a near-duplicate group
    to subtract.

    Counted over the *distinct* headings, so a title repeated three times that
    also near-matches a fourth contributes one pair here and not three. Exact
    repeats are `repeated_subsection_titles`'s to count, so the two numbers never
    describe the same pair. This one exists
    because the organizer prompt was changed to name near-duplicates explicitly
    and the exact counter cannot see whether that worked: on the reports on disk
    it reports 51 while 83 near-pairs go unrecorded.
    """
    distinct = sorted({title.strip().lower() for title in titles if title.strip()})
    tokenized = [(text, _title_tokens(text)) for text in distinct]
    tokenized = [(text, tokens) for text, tokens in tokenized if tokens]
    pairs = 0
    for i, (_, tokens_a) in enumerate(tokenized):
        for _, tokens_b in tokenized[i + 1 :]:
            union = tokens_a | tokens_b
            if union and len(tokens_a & tokens_b) / len(union) >= threshold:
                pairs += 1
    return pairs


@dataclass
class SectionResult:
    section: SectionSpec
    plan: RetrievalPlan
    coverage: list[CoverageResult] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    outline: Outline | None = None
    written: WrittenSection | None = None
    retrieval_runs: list[RetrievalRun] = field(default_factory=list)
    claim_coverage: dict[str, Any] | None = None

    @property
    def markdown(self) -> str:
        return self.written.markdown if self.written else ""

    def dossier_entry(self) -> dict[str, Any]:
        return {
            "section_id": self.section.id,
            "heading": self.section.heading,
            "objective": self.section.objective,
            "queries_executed": self.plan.queries
            + [query for result in self.coverage for query in result.additional_queries],
            "planner": self.plan.as_dict(),
            "coverage": [result.as_dict() for result in self.coverage],
            "outline": self.outline.as_dict() if self.outline else None,
            "written": self.written.as_dict() if self.written else None,
            "claim_coverage": self.claim_coverage,
            "evidence": [item.provenance() for item in self.evidence],
        }


@dataclass
class Report:
    drug: str
    slug: str
    aliases: list[str]
    markdown: str
    sections: list[SectionResult]
    generated_at: str
    stats: dict[str, Any] = field(default_factory=dict)
    # Always present, possibly empty. A compound the corpus supports no
    # structured metadata for still renders every array, and so does a run where
    # extraction failed -- the report is the deliverable, and losing its
    # frontmatter block is not a reason to lose the report.
    metadata: StructuredMetadata = field(default_factory=StructuredMetadata)

    @property
    def sha256(self) -> str:
        return sha256(self.markdown.encode("utf-8")).hexdigest()


class OutputConflictError(RuntimeError):
    """An output changed after the caller authorized its replacement."""


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _check_expected_output(path: Path, expected_sha256: str | None) -> None:
    if expected_sha256 is None:
        if path.exists():
            raise OutputConflictError(f"refusing to overwrite untracked output: {path}")
        return
    if not path.is_file() or _file_sha256(path) != expected_sha256:
        raise OutputConflictError(f"output changed before it could be replaced: {path}")


def _stage_bytes(path: Path, payload: bytes) -> Path:
    handle = tempfile.NamedTemporaryFile(
        mode="wb", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
    )
    staged = Path(handle.name)
    try:
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    return staged


def _claim_note(record: dict[str, Any]) -> str:
    counts = (record.get("after") or record.get("before") or {}).get("by_status") or {}
    planned = sum(counts.values())
    if not planned:
        return ""
    return f", {planned - counts.get('missing', 0)}/{planned} planned details represented"


def _title_case(drug: str) -> str:
    return drug if any(character.isupper() for character in drug) else drug.title()


class ReportBuilder:
    def __init__(
        self,
        config: Config,
        *,
        retriever: HybridRetriever | None,
        llm: LocalLLM,
        embedder: Embedder | None = None,
        debug: DebugWriter | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self.config = config
        self.retriever = retriever
        self.llm = llm
        self.embedder = embedder
        self.log = log
        self.planner = RetrievalPlanner(llm, config)
        self.coverage = CoverageChecker(llm, config)
        self.reranker = Reranker(llm, config)
        self.organizer = ContentOrganizer(llm, config)
        self.writer = SectionWriter(llm, config)
        self.repairer = ClaimRepairer(llm, config)
        self.debug = debug or DebugWriter(
            config.resolve("debug.dir", "debug"),
            enabled=bool(config.get("debug.save_intermediate_results", True)),
        )
        # The sixth operation. It reads the index directly, never the sections'
        # evidence and never their prose, and it is deliberately not given
        # `ped_context` -- see dmm/generation/metadata_extractor.py.
        self.metadata_extractor = MetadataExtractor(
            llm, config, retriever=retriever, debug=self.debug, log=log
        )
        self._ped_context: str | None = None

    @property
    def ped_context(self) -> str:
        """PED.md, read once per run.

        This text is passed to the planner, coverage checker, organizer, and
        writer as audience context. It is never embedded, never indexed, and
        never presented as evidence about a substance.
        """
        if self._ped_context is None:
            path = self.config.resolve("corpus.ped_context", "PED.md")
            self._ped_context = path.read_text(encoding="utf-8") if path.is_file() else ""
        return self._ped_context

    # -- per-section pipeline --------------------------------------------
    def build_section(
        self,
        *,
        drug: str,
        aliases: Sequence[str],
        section: SectionSpec,
        other_sections: Sequence[str],
        already_covered: Sequence[str],
        drug_context: str,
        used_evidence: Collection[str] = (),
        slug: str = "",
    ) -> SectionResult:
        # Debug artifacts are filed under the report's slug, so `debug/<slug>/`
        # and `drafts/rag/<slug>.md` name the same report. They did not: the
        # writer keyed off the display name, so "Clomiphene Citrate (Clomid)"
        # wrote to `debug/clomiphene-citrate-clomid/` while its report was
        # `clomiphene-citrate.md`, and `replay clomiphene-citrate` looked in a
        # directory that did not exist.
        key = slug or slugify(drug)
        debug = self.debug
        final_k = int(self.config.get("retrieval.final_rerank_k", 45))
        max_queries = int(self.config.get("retrieval.max_queries_per_section", 70))
        fusion = {
            "mode": str(self.config.get("retrieval.fusion_mode", "span")).lower(),
            "span_reserve": float(self.config.get("retrieval.span_reserve", 0.6)),
            "max_items_per_source": int(self.config.get("retrieval.max_items_per_source", 8)),
        }

        plan = self.planner.plan(
            drug=drug,
            aliases=aliases,
            section=section,
            ped_context=self.ped_context,
            drug_context=drug_context,
        )
        debug.write_json(key, section.id, "retrieval_plan", plan.as_dict())

        queries = plan.queries[:max_queries]
        run = self.retriever.retrieve(queries, aliases=aliases, demote=used_evidence)
        debug.write_json(key, section.id, "retrieval_results", run.as_dict())
        self.log(
            f"  [retrieve] {section.heading}: {len(queries)} queries -> "
            f"{run.candidates_before_truncation} candidates, {len(run.evidence)} kept"
        )

        runs = [run]
        coverage_results: list[CoverageResult] = []
        executed = list(queries)
        merged = run

        for iteration in range(1, self.coverage.max_iterations + 1):
            result = self.coverage.check(
                drug=drug,
                section=section,
                executed_queries=executed,
                evidence=merged.evidence,
                ped_context=self.ped_context,
                iteration=iteration,
            )
            coverage_results.append(result)
            debug.write_json(key, section.id, f"coverage_pass_{iteration}", result.as_dict())
            remaining = max_queries - len(executed)
            additional = result.additional_queries[:remaining] if remaining > 0 else []
            if not additional:
                break
            extra = self.retriever.retrieve(additional, aliases=aliases, demote=used_evidence)
            debug.write_json(key, section.id, f"additional_results_{iteration}", extra.as_dict())
            runs.append(extra)
            executed.extend(additional)
            merged = merge_runs(runs, final_k, **fusion)
            self.log(
                f"  [coverage {iteration}] {len(result.gaps)} gaps -> {len(additional)} more queries, "
                f"{len(merged.evidence)} evidence items"
            )

        # Headroom only for a reranker that will actually reorder. In rrf mode
        # the reranker truncates in score order, which would discard exactly the
        # span-allocated answers -- they are low-scoring by construction.
        headroom = final_k * 2 if self.reranker.mode == "llm" else final_k
        merged = merge_runs(runs, headroom, **fusion)
        evidence = self.reranker.rerank(
            merged.evidence, drug=drug, section=section, limit=final_k
        )
        debug.write_json(
            key,
            section.id,
            "final_evidence",
            {
                "queries_executed": executed,
                "rerank_mode": self.reranker.mode,
                "ranking": summarize_reranking(evidence),
                "evidence": [item.provenance() for item in evidence],
            },
        )

        outline, written, claim_record = self.compose_section(
            drug=drug,
            section=section,
            evidence=evidence,
            other_sections=other_sections,
            already_covered=already_covered,
            slug=key,
        )

        return SectionResult(
            section=section,
            plan=plan,
            coverage=coverage_results,
            evidence=evidence,
            outline=outline,
            written=written,
            retrieval_runs=runs,
            claim_coverage=claim_record,
        )

    # -- organize and write, over a fixed evidence set ---------------------
    def compose_section(
        self,
        *,
        drug: str,
        section: SectionSpec,
        evidence: Sequence[Evidence],
        other_sections: Sequence[str],
        already_covered: Sequence[str] = (),
        already_stated: Sequence[str] = (),
        slug: str = "",
    ) -> tuple[Outline, WrittenSection, dict[str, Any]]:
        """Organize, write, and check one section over evidence already chosen.

        Split out from ``build_section`` so these three stages can be re-run
        against a saved ``final_evidence.json`` without retrieval. Retrieval is
        deterministic but the corpus and the coverage loop are not frozen in
        time, and a change to organizing or writing that is measured against a
        moving evidence set is not measured at all.
        """
        key = slug or slugify(drug)
        debug = self.debug
        outline = self.organizer.organize(
            drug=drug,
            section=section,
            evidence=evidence,
            other_sections=other_sections,
            ped_context=self.ped_context,
            already_covered=already_covered,
            already_stated=already_stated,
        )
        debug.write_json(key, section.id, "outline", outline.as_dict())

        written = self.writer.write(
            drug=drug,
            section=section,
            outline=outline,
            evidence=evidence,
            other_sections=other_sections,
            already_covered=already_covered,
            ped_context=self.ped_context,
        )
        # What the writer was handed, at the fidelity it was handed it. The
        # summary answers "was E13 assigned, and did it arrive with the source
        # text either side of it"; the rendered block answers "what did that
        # look like", which no other artifact can.
        debug.write_json(
            key,
            section.id,
            "writer_evidence",
            {
                "evidence_ids": written.evidence_ids,
                "items": hydration_summary(written.evidence, written.dispositions),
            },
        )
        debug.write_text(key, section.id, "writer_evidence.txt", written.evidence_block)

        claim_record = self._settle_claims(
            drug=drug, section=section, outline=outline, written=written
        )
        debug.write_json(key, section.id, "claim_coverage", claim_record)
        debug.write_text(key, section.id, "section.md", written.markdown + "\n")
        self.log(
            f"  [write] {section.heading}: {written.word_count} words, "
            f"{len(written.subsection_titles)} subsections"
            + _claim_note(claim_record)
            + (f" ({written.problem})" if written.problem else "")
        )
        return outline, written, claim_record

    def _settle_claims(
        self, *, drug: str, section: SectionSpec, outline: Outline, written: WrittenSection
    ) -> dict[str, Any]:
        """Check the promoted details against the prose, and repair a miss.

        Only details the organizer deliberately promoted are checked. The other
        forty-odd evidence items are supporting material and are meant to be
        usable rather than mandatory: requiring all of them is how a report turns
        into a fact dump and how a header block's molecular weight ends up in
        every section that retrieved it.
        """
        strip = not bool(self.config.get("report.inline_evidence_ids", False))
        markdown, record = self.repairer.repair(
            drug=drug,
            section=section,
            markdown=written.markdown,
            outline=outline,
            clean=lambda raw: clean_section_markdown(raw, section.heading, strip_markers=strip),
        )
        coverage = record.pop("coverage", [])
        if markdown != written.markdown:
            written.markdown = markdown
            written.subsection_titles = [
                line.lstrip("#").strip()
                for line in markdown.split("\n")
                if line.strip().startswith("###")
            ]
            written.word_count = len(markdown.split())
        return record if record.get("before") else coverage_report(coverage)

    # -- whole report ------------------------------------------------------
    def build(self, drug: str, aliases: Sequence[str] = (), *, slug: str | None = None) -> Report:
        # Everything counted below is a delta across this one report. The client
        # is shared across a whole bulk run, so its own counters are running
        # totals: dossiers on disk record 45, 66, 296 and 1152 `llm_calls` for
        # the same nine sections, which made per-compound cost unreadable from
        # the artifacts and any optimisation unmeasurable from them.
        started = time.perf_counter()
        report_slug = slug or slugify(drug)
        opening = self._usage_snapshot()
        sections = self.config.sections()
        headings = [section.heading for section in sections]
        alias_list = [drug, *[alias for alias in aliases if alias and alias.lower() != drug.lower()]]

        results: list[SectionResult] = []
        already_covered: list[str] = []
        used_evidence: set[str] = set()
        drug_context = ""

        for section in sections:
            self.log(f"[section] {section.heading}")
            other = [heading for heading in headings if heading != section.heading]
            result = self.build_section(
                drug=drug,
                aliases=alias_list,
                section=section,
                other_sections=other,
                already_covered=already_covered,
                drug_context=drug_context,
                used_evidence=used_evidence,
                slug=report_slug,
            )
            results.append(result)
            # Only evidence the writer actually received counts as used; items
            # retrieved and then discarded stay fully available to later sections.
            written_ids = set(result.written.evidence_ids if result.written else [])
            used_evidence.update(
                item.doc_id for item in result.evidence if item.label in written_ids
            )
            if result.written and result.written.subsection_titles:
                # One line per title rather than one semicolon-joined line per
                # section. The joined form was easy to skim past: 17 of the 27
                # reports on disk reuse a subsection title, one of them six
                # times, and a later section cannot avoid a title it never
                # really read.
                already_covered.extend(
                    f"{section.heading} — {title}"
                    for title in result.written.subsection_titles
                )
            elif result.written and result.written.markdown:
                already_covered.append(section.heading)
            if section.seeds_drug_context and result.evidence:
                drug_context = evidence_digest(result.evidence, limit=12, chars=200)

        metadata = self._extract_metadata(drug, alias_list[1:], slug=report_slug)
        generated_at = datetime.now(UTC).isoformat()
        markdown = self._assemble(drug, alias_list, results, metadata)
        return Report(
            drug=drug,
            slug=slug or slugify(drug),
            aliases=alias_list[1:],
            markdown=markdown,
            sections=results,
            generated_at=generated_at,
            metadata=metadata,
            stats={
                "sections": len(results),
                "sections_with_content": sum(1 for item in results if item.markdown),
                "total_queries": sum(len(item.dossier_entry()["queries_executed"]) for item in results),
                "total_evidence_items": sum(len(item.evidence) for item in results),
                "distinct_sources": len(
                    {
                        item.source_id
                        for result in results
                        for item in result.evidence
                        if item.source_id
                    }
                ),
                # Breadth and starvation were both invisible in the old block: a
                # report can score 405 evidence items while reading 203 chunks,
                # 78% of them from four sources, and hand a writer 10 of 45.
                "distinct_documents": len(
                    {item.doc_id for result in results for item in result.evidence}
                ),
                "max_items_from_one_source": max(
                    (
                        count
                        for result in results
                        for count in Counter(
                            item.source_id for item in result.evidence if item.source_id
                        ).values()
                    ),
                    default=0,
                ),
                "evidence_reaching_a_writer": sum(
                    len(result.written.evidence_ids) if result.written else 0
                    for result in results
                ),
                **self._usage_delta(opening, started),
                # Nonzero means a structured response was cut off and read back
                # from its complete prefix. The section survived; a num_predict
                # for that role is too tight.
                "salvaged_json_responses": getattr(self.llm, "salvaged_json_count", 0)
                - opening["salvaged"],
                "planned_details": sum(
                    (result.claim_coverage or {}).get("before", {}).get("planned_details", 0)
                    for result in results
                ),
                "planned_details_missing": sum(
                    ((result.claim_coverage or {}).get("after")
                     or (result.claim_coverage or {}).get("before")
                     or {}).get("by_status", {}).get("missing", 0)
                    for result in results
                ),
                # How much of the prose is the corpus's own words rather than
                # the writer's, and how often a heading was written twice. Both
                # were invisible before: a section that transcribes its evidence
                # scores a healthy word count, and one masteron run repeated a
                # subsection title three times without anything noticing.
                "transcribed_sections": sum(
                    1
                    for result in results
                    if result.written
                    and (result.written.transcription_repaired or result.written.clipped_spans)
                ),
                # Worst audience-document overlap in the report. Non-zero at the
                # threshold means PED.md text reached the prose, which no other
                # stat can see -- the transcription ratio measures against the
                # evidence block, and PED.md is not in it.
                "max_audience_overlap_words": max(
                    (
                        result.written.audience_overlap_words
                        for result in results
                        if result.written
                    ),
                    default=0,
                ),
                "max_verbatim_ratio": round(
                    max(
                        (
                            result.written.verbatim_ratio
                            for result in results
                            if result.written
                        ),
                        default=0.0,
                    ),
                    3,
                ),
                "repeated_subsection_titles": sum(
                    count - 1
                    for count in Counter(
                        title.strip().lower()
                        for result in results
                        if result.written
                        for title in result.written.subsection_titles
                        if title.strip()
                    ).values()
                    if count > 1
                ),
                # The same defect one step looser, because the exact count cannot
                # see the thing the mitigation was written against. Measured over
                # the 32 reports on disk: 51 exactly-repeated titles across 20 of
                # them, and 83 *near*-duplicate pairs across 28 -- so a report can
                # score zero above and still open six sections with a rewording of
                # one heading. Counting only exact matches would report the prompt
                # change as a success it has not been shown to be.
                # How often the organizer's title guard fired and its retry was
                # kept. Zero beside a non-zero repeated-title count means the
                # guard never ran; non-zero beside one means it ran and the
                # collisions it could not fix are what is left.
                "title_repairs": sum(
                    result.outline.title_repairs for result in results if result.outline
                ),
                "near_duplicate_subsection_titles": near_duplicate_titles(
                    [
                        title
                        for result in results
                        if result.written
                        for title in result.written.subsection_titles
                        if title.strip()
                    ],
                    threshold=float(
                        self.config.get("generation.subsection_titles.near_duplicate_jaccard", 0.6)
                    ),
                ),
                # What the metadata stage produced, and what it refused. A large
                # `metadata_rejected` beside a small `metadata_items` is the
                # extractor overreaching and grounding holding; both being zero
                # is retrieval finding nothing, which is a different problem.
                "metadata_items": metadata.item_count,
                "metadata_rejected": len(metadata.rejected),
                "metadata_repaired": metadata.repaired,
                "metadata_error": metadata.error or None,
            },
        )

    # -- cost accounting ---------------------------------------------------
    def _usage_snapshot(self) -> dict[str, Any]:
        """The shared clients' running totals, before this report spends any."""
        return {
            "calls": getattr(self.llm, "call_count", 0),
            "salvaged": getattr(self.llm, "salvaged_json_count", 0),
            "retries": getattr(self.llm, "retry_count", 0),
            "embeddings": self.embedder.api_call_count if self.embedder else 0,
            "seconds_by_role": dict(getattr(self.llm, "seconds_by_role", {})),
            "calls_by_role": dict(getattr(self.llm, "calls_by_role", {})),
        }

    def _usage_delta(self, opening: dict[str, Any], started: float) -> dict[str, Any]:
        """What this report cost, by the job each call was doing.

        `seconds_by_role` is what makes an optimisation arguable from an
        artifact: a stage that is claimed to be 7m45s should say so here rather
        than in somebody's notes, and a change that moves the number should be
        visible in the next dossier without a stopwatch.
        """
        before_seconds = opening["seconds_by_role"]
        before_calls = opening["calls_by_role"]
        seconds = {
            role: round(total - before_seconds.get(role, 0.0), 3)
            for role, total in getattr(self.llm, "seconds_by_role", {}).items()
            if round(total - before_seconds.get(role, 0.0), 3) > 0
        }
        calls = {
            role: total - before_calls.get(role, 0)
            for role, total in getattr(self.llm, "calls_by_role", {}).items()
            if total - before_calls.get(role, 0) > 0
        }
        # `llm_calls` counts calls, and a call that had to be retried is still
        # one call. `LocalLLM.call_count` counts transport attempts, so the two
        # differ by exactly the retries -- a masteron run read 74 against 72 by
        # role with no way to tell which number answered which question. The
        # attempt count is worth keeping, under a name that says what it counts,
        # because it is what the model was actually asked to do.
        attempts = getattr(self.llm, "call_count", 0) - opening["calls"]
        return {
            # A client that does not track roles still has to report a call
            # count; falling through to zero would read as "this report was
            # free" rather than "this client cannot say".
            "llm_calls": sum(calls.values()) if calls else attempts,
            "llm_attempts": attempts,
            "llm_retries": getattr(self.llm, "retry_count", 0) - opening["retries"],
            "llm_calls_by_role": calls,
            "llm_seconds_by_role": seconds,
            "embedding_api_calls": (
                self.embedder.api_call_count - opening["embeddings"] if self.embedder else None
            ),
            "wall_seconds": round(time.perf_counter() - started, 3),
        }

    def _extract_metadata(
        self, drug: str, aliases: Sequence[str], *, slug: str = ""
    ) -> StructuredMetadata:
        """Run the structured-metadata stage, and survive it failing.

        A compound whose metadata extraction throws still gets its report. That
        is the same isolation `BulkRunner` applies per compound, one level down:
        nine sections of grounded prose are not worth discarding because a JSON
        response for the frontmatter did not arrive, and a bulk run must not
        acquire a new way to lose a day's work.
        """
        if not self.metadata_extractor.enabled:
            return StructuredMetadata(model=self.metadata_extractor.model)
        self.log("[metadata] structured fields")
        try:
            metadata = self.metadata_extractor.extract(drug=drug, aliases=aliases, slug=slug)
        except Exception as exc:  # noqa: BLE001 - the report is the deliverable
            self.log(f"  [metadata] failed: {type(exc).__name__}: {exc}")
            return StructuredMetadata(
                model=self.metadata_extractor.model, error=f"{type(exc).__name__}: {exc}"
            )
        counts = ", ".join(
            f"{count} {name}" for name, count in metadata.counts().items() if count
        )
        self.log(
            f"  [metadata] {counts or 'nothing grounded'}"
            + (f", {len(metadata.rejected)} rejected" if metadata.rejected else "")
            + (f", {metadata.repaired} recovered by repair" if metadata.repaired else "")
        )
        return metadata

    def _assemble(
        self,
        drug: str,
        aliases: Sequence[str],
        results: Sequence[SectionResult],
        metadata: StructuredMetadata | None = None,
    ) -> str:
        name = _title_case(drug)
        structured = metadata or StructuredMetadata()
        front_matter = render_frontmatter(
            {
                "schema_version": REPORT_SCHEMA_VERSION,
                "name": name,
                "generic_name": drug.lower(),
                "aliases": list(aliases[1:]),
                # Extracted and grounded with the rest of the identity pass, but
                # written here rather than by `frontmatter()`: it is a base field
                # and has sat beside `aliases` since schema 3.
                "drug_classes": [term.id for term in structured.drug_classes],
                "cas_number": "",
                "atc_code": "",
                **structured.frontmatter(),
            }
        )
        parts = [front_matter, f"# {name}", ""]
        for result in results:
            body = result.markdown.strip()
            if not body:
                continue
            parts.extend([f"## {result.section.heading}", "", body, ""])
        return "\n".join(parts).rstrip() + "\n"

    # -- persistence -------------------------------------------------------
    def write_outputs(
        self,
        report: Report,
        *,
        expected_hashes: dict[str, str | None] | None = None,
    ) -> dict[str, Path]:
        output_dir = self.config.resolve("report.output_dir", "drafts/rag")
        dossier_dir = self.config.resolve("report.dossier_dir", "drafts/rag/source-dossiers")
        output_dir.mkdir(parents=True, exist_ok=True)
        dossier_dir.mkdir(parents=True, exist_ok=True)

        report_path = output_dir / f"{report.slug}.md"

        dossier = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "generated_at": report.generated_at,
            "drug": report.drug,
            "aliases": report.aliases,
            "pipeline": "local-rag",
            "corpus": {
                "transcripts_dir": str(self.config.get("corpus.transcripts_dir")),
                "manifest": self._manifest_summary(),
            },
            "models": {
                "planner": self.planner.model,
                "coverage": self.coverage.model,
                "organizer": self.organizer.model,
                "writer": self.writer.model,
                "metadata": self.metadata_extractor.model,
                "embedding": self.embedder.model if self.embedder else None,
                "rerank_mode": self.reranker.mode,
            },
            "retrieval_settings": self.config.get("retrieval"),
            "chunking_settings": self.config.get("chunking"),
            "stats": report.stats,
            "sections": [result.dossier_entry() for result in report.sections],
            # The frontmatter carries evidence references; this is where they
            # resolve. `evidence` holds the same `Evidence.provenance()` records
            # every other stage writes, so a metadata field traces to its source
            # id, chunk id, locator, hash and URL through the machinery that
            # already exists rather than through a second citation system.
            "structured_metadata": report.metadata.dossier(
                schema_version=REPORT_SCHEMA_VERSION
            ),
            "draft_sha256": report.sha256,
        }
        dossier_path = dossier_dir / f"{report.slug}.json"
        report_payload = report.markdown.encode("utf-8")
        dossier_payload = (json.dumps(dossier, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

        if expected_hashes is None:
            report_path.write_bytes(report_payload)
            dossier_path.write_bytes(dossier_payload)
            return {"report": report_path, "dossier": dossier_path}

        staged_report = _stage_bytes(report_path, report_payload)
        staged_dossier: Path | None = None
        try:
            staged_dossier = _stage_bytes(dossier_path, dossier_payload)
            _check_expected_output(report_path, expected_hashes.get("report"))
            _check_expected_output(dossier_path, expected_hashes.get("dossier"))
            os.replace(staged_report, report_path)
            os.replace(staged_dossier, dossier_path)
        finally:
            staged_report.unlink(missing_ok=True)
            if staged_dossier is not None:
                staged_dossier.unlink(missing_ok=True)
        return {"report": report_path, "dossier": dossier_path}

    def _manifest_summary(self) -> dict[str, Any]:
        path = self.config.manifest_path
        if not path.is_file():
            return {}
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return {
            "generated_at": manifest.get("generated_at"),
            "settings": manifest.get("settings"),
            "fact_settings": manifest.get("fact_settings"),
            "source_count": len(manifest.get("sources", {})),
        }

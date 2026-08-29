"""Bulk report generation across the compound catalog.

A single report takes roughly thirteen minutes, so a run over the catalog is
measured in days, not minutes. Everything here follows from that:

* **Triage before generating.** Deciding a compound is too thinly covered
  *after* writing its report costs thirteen wasted minutes. The probe runs the
  deterministic section seed queries with no model call at all — one batched
  embedding plus BM25 — so all 434 compounds can be triaged in minutes and the
  floor tuned before any GPU time is committed.
* **The floor ignores a compound's own catalog entry.** Every compound
  trivially retrieves the record describing it, so counting that would pass
  everything. The question the floor asks is whether anything *else* in the
  corpus discusses this compound.
* **The ledger is JSONL, flushed per compound.** A run killed at hour twenty
  must not lose its record of the previous nineteen, which is exactly what
  rewriting a whole JSON file each time would risk.
* **Resume means "still current", not "a file exists".** The predicate compares
  a corpus fingerprint, so growing the corpus correctly un-skips everything
  rather than leaving stale reports in place.
* **A dead Ollama must stop the run.** Per-compound failures are isolated, but
  without a circuit breaker an infrastructure failure turns two hundred
  compounds into two hundred fast garbage entries that all have to be redone.
"""

from __future__ import annotations

import hashlib
import json
import re
import traceback
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from dmm.debug import slugify
from dmm.retrieval.planner import expand_seeds


@dataclass
class BulkTarget:
    slug: str
    name: str
    aliases: list[str] = field(default_factory=list)
    category: str = ""

    @property
    def entity_terms(self) -> list[str]:
        return [self.name, *self.aliases]


@dataclass
class EvidenceProbe:
    items: int = 0
    distinct_sources: int = 0
    own_catalog_items: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "distinct_sources": self.distinct_sources,
            "own_catalog_items": self.own_catalog_items,
        }


@dataclass
class LedgerEntry:
    slug: str
    name: str
    status: str
    probe: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    words: int = 0
    sections_with_content: int = 0
    evidence_items: int = 0
    # Structured metadata, per compound, so a run of hundreds can be triaged for
    # it without opening a single report. `metadata_items` is what reached the
    # frontmatter and `metadata_fields` breaks that down, because "14 items" and
    # "14 items, none of them esters" are different outcomes and only one of them
    # is worth investigating. `metadata_rejected` alongside a healthy count is
    # grounding doing its job; both at zero is retrieval finding nothing, which
    # is a different problem with a different fix.
    metadata_items: int = 0
    metadata_rejected: int = 0
    metadata_fields: dict[str, int] = field(default_factory=dict)
    metadata_error: str | None = None
    report_sha256: str | None = None
    corpus_fingerprint: str = ""
    error: str | None = None
    duration_seconds: float = 0.0
    finished_at: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {key: value for key, value in self.__dict__.items()}


@dataclass
class BulkStats:
    written: int = 0
    skipped_thin: int = 0
    skipped_current: int = 0
    failed: int = 0
    excluded: int = 0
    # A run's metadata yield at a glance. `compounds_with_esters` and
    # `compounds_with_dosing` are the two the frontend actually renders, and a
    # run where those are near zero across hundreds of compounds is a retrieval
    # or vocabulary problem worth stopping for -- which the total item count on
    # its own would not show.
    metadata_items: int = 0
    metadata_failed: int = 0
    compounds_with_esters: int = 0
    compounds_with_dosing: int = 0

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def corpus_fingerprint(config, manifest: dict[str, Any]) -> str:
    """Identifies the corpus and settings a report was generated against.

    Adding the wiki, editing a transcript, or changing the writer model all
    change this, which is what makes "up to date" mean something.
    """
    payload = {
        "settings": manifest.get("settings"),
        "fact_settings": manifest.get("fact_settings"),
        "sources": sorted(
            (source_id, record.get("sha256", ""))
            for source_id, record in (manifest.get("sources") or {}).items()
        ),
        "models": [
            config.get(f"generation.{role}_model")
            for role in ("planner", "coverage", "organizer", "writer")
        ],
        "retrieval": config.get("retrieval"),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:32]


def load_ledger(path: Path) -> dict[str, dict[str, Any]]:
    """Replay the JSONL ledger; the last entry per slug wins.

    A truncated final line from a killed run is skipped rather than fatal.
    """
    entries: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return entries
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.get("slug"):
            entries[str(record["slug"])] = record
    return entries


class BulkRunner:
    def __init__(
        self,
        config,
        *,
        retriever,
        builder,
        manifest: dict[str, Any],
        ledger_path: Path,
        log: Callable[[str], None] = print,
    ) -> None:
        self.config = config
        self.retriever = retriever
        self.builder = builder
        self.manifest = manifest
        self.ledger_path = ledger_path
        self.log = log
        self.fingerprint = corpus_fingerprint(config, manifest)
        self.stats = BulkStats()
        self._seed_queries: list[str] | None = None

    # -- targets ----------------------------------------------------------
    def targets(self, *, only: Sequence[str] = (), category: str | None = None) -> list[BulkTarget]:
        path = self.config.resolve("corpus.catalog_dir", "catalog") / "compounds.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} is missing. Run `python rag_pipeline.py catalog` first."
            )
        records = json.loads(path.read_text(encoding="utf-8"))
        excluded = {
            str(item).lower()
            for item in (self.config.get("bulk.categories_excluded") or [])
        }
        skip_variants = bool(self.config.get("bulk.skip_variants", True))
        wanted = {item.lower() for item in only}

        out: list[BulkTarget] = []
        for record in records:
            slug = str(record.get("slug") or "")
            if not slug or (wanted and slug.lower() not in wanted):
                continue
            record_category = str(record.get("category") or "")
            if record_category.lower() in excluded:
                self.stats.excluded += 1
                continue
            if skip_variants and record.get("variantOf"):
                # A route variant retrieves its parent's evidence and would
                # produce a near-copy of the parent's report.
                self.stats.excluded += 1
                continue
            if category and record_category.lower() != category.lower():
                continue
            out.append(
                BulkTarget(
                    slug=slug,
                    name=str(record.get("name") or slug),
                    aliases=[str(item) for item in (record.get("aliases") or [])],
                    category=record_category,
                )
            )
        return out

    # -- triage -----------------------------------------------------------
    def seed_queries(self, target: BulkTarget) -> list[str]:
        queries: list[str] = []
        for section in self.config.sections():
            queries.extend(expand_seeds(section, target.name, target.aliases))
        seen: set[str] = set()
        unique = []
        for query in queries:
            key = query.lower()
            if key not in seen:
                seen.add(key)
                unique.append(query)
        return unique

    def probe(self, target: BulkTarget) -> EvidenceProbe:
        """Cheap coverage estimate: no planner, no LLM, one batched embedding.

        Only passages that actually name the compound are counted. Dense search
        returns its full top-k no matter how irrelevant the neighbours are, so
        counting everything it returns would pass every compound in the catalog
        on the strength of unrelated material. And the compound's own catalog
        entry is excluded, because every compound trivially retrieves that.
        """
        run = self.retriever.retrieve(
            self.seed_queries(target),
            aliases=target.entity_terms,
            limit=int(self.config.get("bulk.probe_top_k", 80)),
        )
        own = f"catalog:{target.slug}"
        terms = [term.strip().lower() for term in target.entity_terms if term.strip()]
        if not terms:
            # An empty alternation compiles to a pattern that matches everything,
            # which would pass a nameless compound on the whole corpus.
            return EvidenceProbe()
        pattern = re.compile(
            "|".join(rf"(?<![a-z0-9]){re.escape(term)}" for term in terms)
        )
        external = [
            item
            for item in run.evidence
            if item.source_id != own and pattern.search(item.text.lower())
        ]
        return EvidenceProbe(
            items=len(external),
            distinct_sources=len({item.source_id for item in external}),
            own_catalog_items=sum(1 for item in run.evidence if item.source_id == own),
        )

    def passes_floor(self, probe: EvidenceProbe) -> tuple[bool, str]:
        floor = self.config.get("bulk.evidence_floor") or {}
        min_items = int(floor.get("min_items", 12))
        min_sources = int(floor.get("min_distinct_sources", 3))
        if probe.items < min_items:
            return False, f"{probe.items} evidence items outside its own catalog entry (floor {min_items})"
        if probe.distinct_sources < min_sources:
            return False, f"{probe.distinct_sources} distinct sources (floor {min_sources})"
        return True, ""

    # -- resume -----------------------------------------------------------
    def is_current(self, target: BulkTarget, ledger: dict[str, dict[str, Any]]) -> bool:
        entry = ledger.get(target.slug)
        if not entry or entry.get("status") != "written":
            return False
        if entry.get("corpus_fingerprint") != self.fingerprint:
            return False
        report = self.config.resolve("report.output_dir", "drafts/rag") / f"{target.slug}.md"
        if not report.is_file():
            return False
        # Hash the decoded text, not the raw bytes: Path.write_text translates
        # newlines on Windows, so the file's bytes never match the hash of the
        # markdown string the ledger recorded, and every report would look stale.
        digest = hashlib.sha256(report.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
        return digest == entry.get("report_sha256")

    def append(self, entry: LedgerEntry) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry.as_dict(), ensure_ascii=False) + "\n")
            handle.flush()

    # -- run --------------------------------------------------------------
    def run(
        self,
        *,
        only: Sequence[str] = (),
        category: str | None = None,
        limit: int | None = None,
        force: bool = False,
        probe_only: bool = False,
    ) -> BulkStats:
        targets = self.targets(only=only, category=category)
        ledger = {} if force else load_ledger(self.ledger_path)
        self.log(f"[bulk] {len(targets)} candidate compounds ({self.stats.excluded} excluded by category or variant)")

        # Triage everything first so the run order can favour coverage and the
        # skip list is known before any generation starts.
        triaged: list[tuple[BulkTarget, EvidenceProbe, bool, str]] = []
        for target in targets:
            probe = self.probe(target)
            ok, reason = self.passes_floor(probe)
            triaged.append((target, probe, ok, reason))
        triaged.sort(key=lambda row: (-row[1].items, row[0].slug))

        if probe_only:
            self._write_probe_report(triaged)
            passing = sum(1 for _, _, ok, _ in triaged if ok)
            self.stats.skipped_thin = len(triaged) - passing
            self.log(f"[probe] {passing} clear the floor, {len(triaged) - passing} below it")
            return self.stats

        consecutive_failures = 0
        breaker = int(self.config.get("bulk.abort_after_consecutive_failures", 5))
        processed = 0

        for target, probe, ok, reason in triaged:
            if limit is not None and processed >= limit:
                break
            if not ok:
                self.stats.skipped_thin += 1
                self.append(LedgerEntry(
                    slug=target.slug, name=target.name, status="skipped_thin",
                    probe=probe.as_dict(), reason=reason,
                    corpus_fingerprint=self.fingerprint,
                    finished_at=datetime.now(UTC).isoformat(),
                ))
                continue
            if not force and self.is_current(target, ledger):
                self.stats.skipped_current += 1
                continue

            processed += 1
            started = datetime.now(UTC)
            self.log(f"[bulk] {target.slug} ({probe.items} evidence items, {target.category})")
            try:
                report = self.builder.build(target.name, target.aliases, slug=target.slug)
                self.builder.write_outputs(report)
                self.log(
                    f"  [meta] {report.stats.get('metadata_items', 0)} fields, "
                    f"{report.stats.get('metadata_rejected', 0)} rejected"
                    + (f" ({report.stats['metadata_error']})"
                       if report.stats.get("metadata_error") else "")
                )
            except Exception as exc:  # noqa: BLE001 - one compound must not end the run
                consecutive_failures += 1
                self.stats.failed += 1
                self._write_failure(target, exc)
                self.append(LedgerEntry(
                    slug=target.slug, name=target.name, status="failed",
                    probe=probe.as_dict(), error=f"{type(exc).__name__}: {exc}",
                    corpus_fingerprint=self.fingerprint,
                    duration_seconds=(datetime.now(UTC) - started).total_seconds(),
                    finished_at=datetime.now(UTC).isoformat(),
                ))
                self.log(f"[fail] {target.slug}: {type(exc).__name__}: {exc}")
                if breaker and consecutive_failures >= breaker:
                    self.log(
                        f"[abort] {consecutive_failures} consecutive failures; "
                        "this looks like infrastructure, not content"
                    )
                    break
                continue

            consecutive_failures = 0
            self.stats.written += 1
            metadata = getattr(report, "metadata", None)
            counts = metadata.counts() if metadata is not None else {}
            if metadata is not None and metadata.error:
                # Isolated one level down: the report was written, only its
                # frontmatter is thin. Counted separately so a run that produced
                # two hundred good drafts with no metadata is visible as that,
                # rather than as two hundred successes.
                self.stats.metadata_failed += 1
            self.append(LedgerEntry(
                slug=target.slug, name=target.name, status="written",
                probe=probe.as_dict(),
                words=len(report.markdown.split()),
                sections_with_content=int(report.stats.get("sections_with_content", 0)),
                evidence_items=int(report.stats.get("total_evidence_items", 0)),
                metadata_items=int(report.stats.get("metadata_items", 0)),
                metadata_rejected=int(report.stats.get("metadata_rejected", 0)),
                metadata_fields={name: count for name, count in counts.items() if count},
                metadata_error=report.stats.get("metadata_error"),
                report_sha256=hashlib.sha256(report.markdown.encode("utf-8")).hexdigest(),
                corpus_fingerprint=self.fingerprint,
                duration_seconds=(datetime.now(UTC) - started).total_seconds(),
                finished_at=datetime.now(UTC).isoformat(),
            ))
            self.stats.metadata_items += int(report.stats.get("metadata_items", 0))
            if counts.get("esters"):
                self.stats.compounds_with_esters += 1
            if counts.get("reported_dosing"):
                self.stats.compounds_with_dosing += 1
        return self.stats

    # -- artifacts --------------------------------------------------------
    def _write_probe_report(self, triaged) -> None:
        path = self.ledger_path.with_name("bulk-probe.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "generated_at": datetime.now(UTC).isoformat(),
                    "corpus_fingerprint": self.fingerprint,
                    "floor": self.config.get("bulk.evidence_floor"),
                    "compounds": [
                        {
                            "slug": target.slug,
                            "name": target.name,
                            "category": target.category,
                            "passes": ok,
                            "reason": reason,
                            **probe.as_dict(),
                        }
                        for target, probe, ok, reason in triaged
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        self.log(f"[probe] wrote {path}")

    def _write_failure(self, target: BulkTarget, exc: BaseException) -> None:
        directory = self.config.resolve("debug.dir", "debug") / slugify(target.slug)
        try:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "failure.txt").write_text(
                "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
                encoding="utf-8",
            )
        except OSError:
            pass

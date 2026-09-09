"""Bulk report generation across the compound catalog.

A single report takes roughly thirteen minutes, so a run over the catalog is
measured in days, not minutes. Everything here follows from that:

* **Triage before generating.** Deciding a compound is too thinly covered
  *after* writing its report costs thirteen wasted minutes. The probe runs the
  deterministic section seed queries with no model call at all — one batched
  embedding plus BM25 — so the floor can be tuned before any GPU time is
  committed. Measured on 2026-08-30, that is ~0.1 compounds/s: about one hour
  fifty for the 411 candidates, not the "minutes" this file claimed before the
  phase was instrumented and anyone could see how long it actually took.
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
* **`--force` is the escape hatch, and it really does overwrite.** Outputs that
  no ledger entry vouches for are conflicts, which is right by default: a
  hand-edited report should not be silently replaced. But a conflict with no way
  out strands a compound forever — a report written by the single-compound
  `report` command can never be picked up by a bulk run. `force=True` skips the
  conflict check *and* writes unguarded, so the escape hatch cannot itself be
  blocked by the protection it exists to bypass. `fresh=True` regenerates
  current reports while leaving that protection intact.
* **A run announces its plan before doing any of it.** Triage is minutes of
  silence and generation is days of it, so both phases report progress, and the
  plan — how many to generate, skip, or refuse — is logged up front rather than
  discovered one compound at a time.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from dmm.debug import slugify
from dmm.generation.report_builder import OutputConflictError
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
    # Three prose-quality numbers, carried here so a finished bulk run can be
    # judged from one JSONL file instead of by opening 138 dossiers. They are
    # already computed per report in `report_builder`'s stats block; the only
    # thing that was missing was somewhere to read them in aggregate.
    #
    # They exist because TODO.md item 9 says "the next bulk run says whether that
    # was enough" about a prompt mitigation for repeated subsection titles, and
    # without these that sentence is not true of any artifact the run produces.
    # `near_duplicate_subsection_titles` is the one that matters most: the exact
    # counter sees 51 across the reports on disk and the loose one sees 85, and
    # near-duplicates are what the prompt change was actually aimed at.
    repeated_subsection_titles: int = 0
    near_duplicate_subsection_titles: int = 0
    title_repairs: int = 0
    transcribed_sections: int = 0
    max_verbatim_ratio: float = 0.0
    # Added after the fact, and after it mattered: the PED.md guard shipped
    # between the two halves of the item-7 run, and the only way to tell which
    # reports predated it was to read 192 dossiers, because this one stat never
    # reached the ledger with the other four.
    max_audience_overlap_words: int = 0
    report_sha256: str | None = None
    dossier_sha256: str | None = None
    hash_format: str | None = None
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
    conflicts: int = 0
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

    `storage.dense_backend` is here and the rest of `storage` is not, which is a
    deliberate line. Where the vectors live does not change a report; *how a
    tied document is ranked* does. The two backends resolve ties differently and
    RRF turns a tie into a real difference -- measured across three compounds, 6
    of 48 retrieval windows changed membership -- so a corpus generated half on
    each is not one corpus. Neither the ledger nor the frontmatter records the
    backend, so without this the two halves would be indistinguishable.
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
        "dense_backend": config.get("storage.dense_backend", "qdrant"),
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


def load_successful_entries(path: Path) -> dict[str, dict[str, Any]]:
    """Replay the ledger while retaining the last trusted output per slug."""
    entries: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return entries
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.get("slug") and record.get("status") == "written":
            entries[str(record["slug"])] = record
    return entries


@dataclass
class OutputState:
    status: str
    expected_hashes: dict[str, str | None]
    reason: str = ""


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _format_duration(seconds: float) -> str:
    """Coarse, human-scale duration. A run is measured in days, so seconds of
    precision on a twenty-hour estimate would be false confidence."""
    total = max(int(seconds), 0)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


class BulkRunner:
    # Triage runs at a few compounds a second, so a line per compound would be
    # noise and a line per run would be silence.
    TRIAGE_LOG_EVERY = 25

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
    def output_state(
        self, target: BulkTarget, successful: dict[str, dict[str, Any]]
    ) -> OutputState:
        entry = successful.get(target.slug)
        report = self.config.resolve("report.output_dir", "drafts/rag") / f"{target.slug}.md"
        dossier = self.config.resolve(
            "report.dossier_dir", "drafts/rag/source-dossiers"
        ) / f"{target.slug}.json"
        exists = (report.is_file(), dossier.is_file())
        if not any(exists):
            return OutputState("absent", {"report": None, "dossier": None})
        if not all(exists):
            missing = dossier if exists[0] else report
            return OutputState("conflict", {}, f"incomplete output pair; missing {missing}")
        if entry is None or not entry.get("report_sha256"):
            return OutputState("conflict", {}, "existing outputs have no successful ledger entry")

        actual_report = _file_sha256(report)
        if entry.get("hash_format") == "utf8-bytes-v1":
            report_matches = actual_report == entry.get("report_sha256")
        else:
            # Legacy ledgers hashed decoded text because write_text translated
            # newlines on Windows. Accept that once, then migrate on the next write.
            report_matches = (
                hashlib.sha256(report.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
                == entry.get("report_sha256")
            )
        if not report_matches:
            return OutputState("conflict", {}, f"report differs from ledger: {report}")

        actual_dossier = _file_sha256(dossier)
        expected_dossier = entry.get("dossier_sha256")
        if expected_dossier:
            dossier_matches = actual_dossier == expected_dossier
        else:
            try:
                dossier_matches = (
                    json.loads(dossier.read_text(encoding="utf-8")).get("draft_sha256")
                    == entry.get("report_sha256")
                )
            except (json.JSONDecodeError, OSError):
                dossier_matches = False
        if not dossier_matches:
            return OutputState("conflict", {}, f"dossier differs from ledger: {dossier}")

        expected = {"report": actual_report, "dossier": actual_dossier}
        status = "current" if entry.get("corpus_fingerprint") == self.fingerprint else "stale"
        return OutputState(status, expected)

    def is_current(self, target: BulkTarget, ledger: dict[str, dict[str, Any]]) -> bool:
        """Compatibility wrapper for callers that already loaded successful entries."""
        return self.output_state(target, ledger).status == "current"

    @staticmethod
    def _action_for(
        passes_floor: bool,
        state: OutputState | None,
        *,
        regenerate: bool,
        force: bool,
    ) -> str:
        """What the run will do with one triaged compound.

        Shared by the plan summary and the loop that carries it out, so the two
        cannot drift: a run that announces "123 to generate" generates 123.
        """
        if not passes_floor:
            return "skipped_thin"
        assert state is not None
        if state.status == "conflict":
            return "generate" if force else "conflict"
        if not regenerate and state.status == "current":
            return "skipped_current"
        return "generate"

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
        fresh: bool = False,
        force: bool = False,
        probe_only: bool = False,
    ) -> BulkStats:
        targets = self.targets(only=only, category=category)
        successful = load_successful_entries(self.ledger_path)
        regenerate = fresh or force
        self.log(f"[bulk] {len(targets)} candidate compounds ({self.stats.excluded} excluded by category or variant)")

        # Triage everything first so the run order can favour coverage and the
        # skip list is known before any generation starts. This is minutes of
        # work with no model call, so it reports progress rather than going
        # quiet for the whole of it.
        triaged: list[tuple[BulkTarget, EvidenceProbe, bool, str]] = []
        # perf_counter, not monotonic: the latter ticks every ~16ms on Windows,
        # so a fast probe run divides by a zero elapsed and reports "0.0/s".
        triage_started = time.perf_counter()
        self.log(f"[triage] probing {len(targets)} compounds against the evidence floor")
        for position, target in enumerate(targets, start=1):
            probe = self.probe(target)
            ok, reason = self.passes_floor(probe)
            triaged.append((target, probe, ok, reason))
            if position % self.TRIAGE_LOG_EVERY and position != len(targets):
                continue
            elapsed = time.perf_counter() - triage_started
            passing = sum(1 for _, _, row_ok, _ in triaged if row_ok)
            pace = ""
            if elapsed > 0:
                rate = position / elapsed
                remaining = (len(targets) - position) / rate
                # Compounds per *minute*, not per second, and the reason is a
                # real run: the 2026-09-05 probe held a steady 0.018/s and
                # printed "0.0/s" on all seventeen of its progress lines for
                # six and a half hours. The ETA beside it was correct the whole
                # time, which made the zero read as a broken clock rather than
                # as a unit that is simply too large for this scale.
                pace = f", {rate * 60:.1f}/min, {_format_duration(remaining)} left"
            self.log(
                f"[triage] {position}/{len(targets)} probed, "
                f"{passing} clear the floor{pace}"
            )
        triaged.sort(key=lambda row: (-row[1].items, row[0].slug))

        if probe_only:
            self._write_probe_report(triaged)
            passing = sum(1 for _, _, ok, _ in triaged if ok)
            self.stats.skipped_thin = len(triaged) - passing
            self.log(f"[probe] {passing} clear the floor, {len(triaged) - passing} below it")
            return self.stats

        # Classify every output up front so the run can state how much work it
        # is about to do. Discovering that one compound at a time is what makes
        # a multi-day run impossible to tell apart from a stuck one.
        states = [
            self.output_state(target, successful) if ok else None
            for target, _, ok, _ in triaged
        ]
        actions = [
            self._action_for(ok, state, regenerate=regenerate, force=force)
            for (_, _, ok, _), state in zip(triaged, states)
        ]
        tally = Counter(actions)
        planned = tally["generate"] if limit is None else min(limit, tally["generate"])
        self.log(
            f"[plan] {planned} to generate, {tally['skipped_current']} already current, "
            f"{tally['conflict']} conflicts, {tally['skipped_thin']} below the floor"
            + (" (force: existing outputs will be overwritten)" if force else "")
        )

        consecutive_failures = 0
        breaker = int(self.config.get("bulk.abort_after_consecutive_failures", 5))
        processed = 0
        durations: list[float] = []

        for (target, probe, ok, reason), state, action in zip(triaged, states, actions):
            if limit is not None and processed >= limit:
                break
            if action == "skipped_thin":
                self.stats.skipped_thin += 1
                self.append(LedgerEntry(
                    slug=target.slug, name=target.name, status="skipped_thin",
                    probe=probe.as_dict(), reason=reason,
                    corpus_fingerprint=self.fingerprint,
                    finished_at=datetime.now(UTC).isoformat(),
                ))
                continue
            if action == "conflict":
                self.stats.conflicts += 1
                self.append(LedgerEntry(
                    slug=target.slug, name=target.name, status="conflict",
                    probe=probe.as_dict(), reason=state.reason,
                    corpus_fingerprint=self.fingerprint,
                    finished_at=datetime.now(UTC).isoformat(),
                ))
                self.log(f"[conflict] {target.slug}: {state.reason} (--force overrides)")
                continue
            if action == "skipped_current":
                self.stats.skipped_current += 1
                continue

            processed += 1
            started = datetime.now(UTC)
            eta = ""
            if durations:
                mean = sum(durations) / len(durations)
                eta = f", ~{_format_duration(mean * max(planned - processed + 1, 0))} left"
            self.log(
                f"[bulk] {processed}/{planned} {target.slug} "
                f"({probe.items} evidence items, {target.category}{eta})"
            )
            try:
                report = self.builder.build(target.name, target.aliases, slug=target.slug)
                # Under force the guard is dropped entirely rather than handed
                # the hashes it would reject: an escape hatch that the
                # protection can still veto is not an escape hatch.
                paths = self.builder.write_outputs(
                    report, expected_hashes=None if force else state.expected_hashes
                )
                self.log(
                    f"  [meta] {report.stats.get('metadata_items', 0)} fields, "
                    f"{report.stats.get('metadata_rejected', 0)} rejected"
                    + (f" ({report.stats['metadata_error']})"
                       if report.stats.get("metadata_error") else "")
                )
            except OutputConflictError as exc:
                self.stats.conflicts += 1
                self.append(LedgerEntry(
                    slug=target.slug, name=target.name, status="conflict",
                    probe=probe.as_dict(), reason=str(exc),
                    corpus_fingerprint=self.fingerprint,
                    duration_seconds=(datetime.now(UTC) - started).total_seconds(),
                    finished_at=datetime.now(UTC).isoformat(),
                ))
                self.log(f"[conflict] {target.slug}: {exc}")
                continue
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
            elapsed = (datetime.now(UTC) - started).total_seconds()
            durations.append(elapsed)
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
                repeated_subsection_titles=int(
                    report.stats.get("repeated_subsection_titles", 0)
                ),
                near_duplicate_subsection_titles=int(
                    report.stats.get("near_duplicate_subsection_titles", 0)
                ),
                title_repairs=int(report.stats.get("title_repairs", 0)),
                transcribed_sections=int(report.stats.get("transcribed_sections", 0)),
                max_verbatim_ratio=float(report.stats.get("max_verbatim_ratio", 0.0)),
                max_audience_overlap_words=int(
                    report.stats.get("max_audience_overlap_words", 0) or 0
                ),
                report_sha256=_file_sha256(paths["report"]),
                dossier_sha256=_file_sha256(paths["dossier"]),
                hash_format="utf8-bytes-v1",
                corpus_fingerprint=self.fingerprint,
                duration_seconds=elapsed,
                finished_at=datetime.now(UTC).isoformat(),
            ))
            self.stats.metadata_items += int(report.stats.get("metadata_items", 0))
            if counts.get("esters"):
                self.stats.compounds_with_esters += 1
            if counts.get("reported_dosing"):
                self.stats.compounds_with_dosing += 1
        self.log(
            f"[bulk] done: {self.stats.written} written, {self.stats.skipped_current} current, "
            f"{self.stats.skipped_thin} thin, {self.stats.conflicts} conflicts, "
            f"{self.stats.failed} failed"
            + (f" in {_format_duration(sum(durations))} of generation" if durations else "")
        )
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

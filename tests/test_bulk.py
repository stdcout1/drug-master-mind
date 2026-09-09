"""Bulk generation: triage, resume, and failure isolation.

A full run is measured in days, so every test here guards something that would
otherwise cost hours: generating a report for a compound the corpus cannot
support, redoing work a previous run finished, or letting a dead model server
burn through the whole catalog producing failures.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from dmm.generation.bulk import (
    BulkRunner,
    BulkTarget,
    corpus_fingerprint,
    load_ledger,
    load_successful_entries,
)
from dmm.generation.metadata import DoseReport, Ester, StructuredMetadata
from dmm.generation.report_builder import OutputConflictError
from dmm.ingestion.indexer import load_manifest

from tests.conftest import ingest, open_retriever, write_transcript
from tests.test_catalog_ingestion import TREN, write_catalog

SELANK = {"id": "cx-2", "slug": "selank", "name": "Selank", "category": "Peptides",
          "use": "Anxiolytic peptide.", "mechanism": "Tuftsin analogue."}
VARIANT = {"id": "cx-3", "slug": "selank-aerosol-kit", "name": "Selank Aerosol Kit",
           "category": "Peptides", "variantOf": "selank", "use": "The intranasal kit."}
SHARPS = {"id": "cx-4", "slug": "sharps-container", "name": "Sharps Container",
          "category": "Injection Supplies", "use": "Safe disposal of used needles."}


@dataclass
class FakeReport:
    drug: str
    slug: str
    markdown: str = "---\nname: X\n---\n\n# X\n\n## Overview\n\nBody text."
    stats: dict = field(default_factory=lambda: {
        "sections_with_content": 2,
        "total_evidence_items": 20,
        "metadata_items": 4,
        "metadata_rejected": 3,
        "metadata_error": None,
    })
    metadata: StructuredMetadata = field(
        default_factory=lambda: StructuredMetadata(
            esters=[Ester(id="acetate", name="Acetate")],
            reported_dosing=[DoseReport(context="performance_use_report")],
        )
    )


class FakeBuilder:
    """Stands in for ReportBuilder so a bulk run costs no model calls."""

    def __init__(
        self, *, fail_on=(), output_dir: Path | None = None, dossier_dir: Path | None = None
    ) -> None:
        self.fail_on = set(fail_on)
        self.output_dir = output_dir
        self.dossier_dir = dossier_dir or (output_dir / "source-dossiers" if output_dir else None)
        self.built: list[str] = []

    def build(self, drug, aliases=(), *, slug=None):
        self.built.append(slug or drug)
        if (slug or drug) in self.fail_on:
            raise RuntimeError("model server unreachable")
        return FakeReport(drug=drug, slug=slug or drug)

    def write_outputs(self, report, *, expected_hashes=None):
        if self.output_dir is None:
            return {}
        self.output_dir.mkdir(parents=True, exist_ok=True)
        assert self.dossier_dir is not None
        self.dossier_dir.mkdir(parents=True, exist_ok=True)
        report_path = self.output_dir / f"{report.slug}.md"
        dossier_path = self.dossier_dir / f"{report.slug}.json"
        paths = {"report": report_path, "dossier": dossier_path}
        if expected_hashes is not None:
            for name, path in paths.items():
                expected = expected_hashes.get(name)
                if expected is None and path.exists():
                    raise OutputConflictError(f"refusing to overwrite untracked output: {path}")
                if expected is not None and (
                    not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected
                ):
                    raise OutputConflictError(f"output changed before it could be replaced: {path}")
        report_path.write_bytes(report.markdown.encode("utf-8"))
        dossier_path.write_bytes(json.dumps({
            "draft_sha256": hashlib.sha256(report.markdown.encode("utf-8")).hexdigest()
        }).encode("utf-8"))
        return paths


@pytest.fixture
def bulk_config(config, workspace):
    write_catalog(workspace / "catalog", [TREN, SELANK, VARIANT, SHARPS])
    config.data["corpus"]["catalog_dir"] = str(workspace / "catalog")
    config.data["corpus"]["index_catalog"] = True
    config.data["report"]["output_dir"] = str(workspace / "out")
    config.data["report"]["dossier_dir"] = str(workspace / "out" / "source-dossiers")
    config.data["bulk"] = {
        "ledger": str(workspace / "out" / "bulk-ledger.jsonl"),
        "categories_excluded": ["Injection Supplies"],
        "skip_variants": True,
        "debug": False,
        "abort_after_consecutive_failures": 2,
        "probe_top_k": 40,
        "evidence_floor": {"min_items": 2, "min_distinct_sources": 1},
    }
    return config


def make_runner(config, embedder, retriever, *, builder=None, workspace=None):
    return BulkRunner(
        config,
        retriever=retriever,
        builder=builder or FakeBuilder(output_dir=config.resolve("report.output_dir")),
        manifest=load_manifest(config.manifest_path),
        ledger_path=config.resolve("bulk.ledger"),
        log=lambda message: None,
    )


def seed_corpus(config, embedder, workspace):
    write_transcript(
        workspace / "transcripts", "v1", "Tren talk",
        ["Trenbolone binds the androgen receptor with high affinity. " * 3,
         "Trenbolone also has progestogenic activity worth noting. " * 3],
        drugs=["trenbolone"],
    )
    write_transcript(
        workspace / "transcripts", "v2", "More tren",
        ["Trenbolone suppresses HDL substantially in most users. " * 3], drugs=["trenbolone"],
    )
    ingest(config, embedder)


# -- targets ---------------------------------------------------------------
def test_non_pharmacological_categories_are_excluded(bulk_config, embedder, workspace):
    seed_corpus(bulk_config, embedder, workspace)
    with open_retriever(bulk_config, embedder) as retriever:
        runner = make_runner(bulk_config, embedder, retriever)
        slugs = {target.slug for target in runner.targets()}
    assert "sharps-container" not in slugs, "a sharps container is not a compound"
    assert "trenbolone" in slugs


def test_route_variants_are_excluded(bulk_config, embedder, workspace):
    seed_corpus(bulk_config, embedder, workspace)
    with open_retriever(bulk_config, embedder) as retriever:
        runner = make_runner(bulk_config, embedder, retriever)
        slugs = {target.slug for target in runner.targets()}
    assert "selank-aerosol-kit" not in slugs
    assert "selank" in slugs


def test_missing_catalog_is_a_clear_error(config, embedder, workspace):
    config.data["corpus"]["catalog_dir"] = str(workspace / "absent")
    config.data["bulk"] = {"ledger": str(workspace / "l.jsonl")}
    write_transcript(workspace / "transcripts", "v1", "T", ["Content here. " * 6])
    ingest(config, embedder)
    with open_retriever(config, embedder) as retriever:
        runner = make_runner(config, embedder, retriever)
        with pytest.raises(FileNotFoundError, match="Run `python rag_pipeline.py catalog`"):
            runner.targets()


# -- triage ----------------------------------------------------------------
def test_the_probe_ignores_a_compounds_own_catalog_entry(bulk_config, embedder, workspace):
    """Otherwise every compound trivially clears the floor on its own blurb."""
    seed_corpus(bulk_config, embedder, workspace)
    with open_retriever(bulk_config, embedder) as retriever:
        runner = make_runner(bulk_config, embedder, retriever)
        selank = next(t for t in runner.targets() if t.slug == "selank")
        probe = runner.probe(selank)
    assert probe.own_catalog_items >= 1, "its own entry must be found"
    assert probe.items < 2, "but must not count toward coverage"


def test_a_target_with_no_usable_name_counts_nothing(bulk_config, embedder, workspace):
    """An empty alternation matches every string, which would pass everything."""
    seed_corpus(bulk_config, embedder, workspace)
    with open_retriever(bulk_config, embedder) as retriever:
        runner = make_runner(bulk_config, embedder, retriever)
        probe = runner.probe(BulkTarget(slug="blank", name="  ", aliases=["", " "]))
    assert probe.items == 0
    assert probe.distinct_sources == 0


def test_a_well_covered_compound_clears_the_floor(bulk_config, embedder, workspace):
    seed_corpus(bulk_config, embedder, workspace)
    with open_retriever(bulk_config, embedder) as retriever:
        runner = make_runner(bulk_config, embedder, retriever)
        tren = next(t for t in runner.targets() if t.slug == "trenbolone")
        ok, reason = runner.passes_floor(runner.probe(tren))
    assert ok, reason


def test_thin_compounds_are_skipped_and_logged(bulk_config, embedder, workspace):
    seed_corpus(bulk_config, embedder, workspace)
    builder = FakeBuilder(output_dir=bulk_config.resolve("report.output_dir"))
    with open_retriever(bulk_config, embedder) as retriever:
        runner = make_runner(bulk_config, embedder, retriever, builder=builder)
        stats = runner.run()

    assert "selank" not in builder.built, "a compound below the floor must not be generated"
    ledger = load_ledger(bulk_config.resolve("bulk.ledger"))
    assert ledger["selank"]["status"] == "skipped_thin"
    assert "evidence items" in ledger["selank"]["reason"]
    assert stats.skipped_thin >= 1


def test_probe_only_generates_nothing_but_writes_the_report(bulk_config, embedder, workspace):
    seed_corpus(bulk_config, embedder, workspace)
    builder = FakeBuilder(output_dir=bulk_config.resolve("report.output_dir"))
    with open_retriever(bulk_config, embedder) as retriever:
        runner = make_runner(bulk_config, embedder, retriever, builder=builder)
        runner.run(probe_only=True)

    assert builder.built == []
    report = bulk_config.resolve("bulk.ledger").with_name("bulk-probe.json")
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["floor"]["min_items"] == 2
    assert {row["slug"] for row in payload["compounds"]} == {"trenbolone", "selank"}


# -- resume ----------------------------------------------------------------
def test_a_current_report_is_skipped_on_rerun(bulk_config, embedder, workspace):
    seed_corpus(bulk_config, embedder, workspace)
    with open_retriever(bulk_config, embedder) as retriever:
        first = make_runner(bulk_config, embedder, retriever)
        first.run()
        builder = FakeBuilder(output_dir=bulk_config.resolve("report.output_dir"))
        second = make_runner(bulk_config, embedder, retriever, builder=builder)
        stats = second.run()

    assert builder.built == [], "nothing should be regenerated"
    assert stats.skipped_current >= 1


def test_a_changed_corpus_un_skips_everything(bulk_config, embedder, workspace):
    seed_corpus(bulk_config, embedder, workspace)
    with open_retriever(bulk_config, embedder) as retriever:
        make_runner(bulk_config, embedder, retriever).run()

    # Growing the corpus must invalidate reports generated against the old one.
    write_transcript(workspace / "transcripts", "v3", "New", ["Trenbolone and joints. " * 6],
                     drugs=["trenbolone"])
    ingest(bulk_config, embedder)

    builder = FakeBuilder(output_dir=bulk_config.resolve("report.output_dir"))
    with open_retriever(bulk_config, embedder) as retriever:
        runner = make_runner(bulk_config, embedder, retriever, builder=builder)
        runner.run()
    assert "trenbolone" in builder.built


def test_force_regenerates_a_current_report(bulk_config, embedder, workspace):
    seed_corpus(bulk_config, embedder, workspace)
    with open_retriever(bulk_config, embedder) as retriever:
        make_runner(bulk_config, embedder, retriever).run()
        builder = FakeBuilder(output_dir=bulk_config.resolve("report.output_dir"))
        make_runner(bulk_config, embedder, retriever, builder=builder).run(force=True)
    assert "trenbolone" in builder.built


def test_fresh_regenerates_a_current_report(bulk_config, embedder, workspace):
    seed_corpus(bulk_config, embedder, workspace)
    with open_retriever(bulk_config, embedder) as retriever:
        make_runner(bulk_config, embedder, retriever).run()
        builder = FakeBuilder(output_dir=bulk_config.resolve("report.output_dir"))
        make_runner(bulk_config, embedder, retriever, builder=builder).run(fresh=True)
    assert "trenbolone" in builder.built


def test_force_overwrites_an_edited_report(bulk_config, embedder, workspace):
    """--force is the escape hatch, so the protection must not be able to veto it."""
    seed_corpus(bulk_config, embedder, workspace)
    with open_retriever(bulk_config, embedder) as retriever:
        make_runner(bulk_config, embedder, retriever).run()
        report_path = bulk_config.resolve("report.output_dir") / "trenbolone.md"
        report_path.write_text("hand edited", encoding="utf-8")
        builder = FakeBuilder(output_dir=bulk_config.resolve("report.output_dir"))
        stats = make_runner(bulk_config, embedder, retriever, builder=builder).run(force=True)
    assert "trenbolone" in builder.built
    assert report_path.read_text(encoding="utf-8") != "hand edited"
    assert stats.conflicts == 0
    assert stats.written == 1


def test_force_adopts_outputs_no_ledger_entry_vouches_for(bulk_config, embedder, workspace):
    """A report written by the single-compound command is otherwise stranded."""
    seed_corpus(bulk_config, embedder, workspace)
    report_path = bulk_config.resolve("report.output_dir") / "trenbolone.md"
    dossier_path = bulk_config.resolve("report.dossier_dir") / "trenbolone.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    dossier_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("written by `report`, not `bulk`", encoding="utf-8")
    dossier_path.write_text("{}", encoding="utf-8")
    builder = FakeBuilder(output_dir=bulk_config.resolve("report.output_dir"))
    with open_retriever(bulk_config, embedder) as retriever:
        stats = make_runner(bulk_config, embedder, retriever, builder=builder).run(force=True)
    assert "trenbolone" in builder.built
    assert stats.conflicts == 0
    entry = load_successful_entries(bulk_config.resolve("bulk.ledger"))["trenbolone"]
    assert entry["report_sha256"] == hashlib.sha256(report_path.read_bytes()).hexdigest()


def test_fresh_does_not_clear_a_conflict(bulk_config, embedder, workspace):
    """--fresh regenerates current reports; only --force overrides protection."""
    seed_corpus(bulk_config, embedder, workspace)
    report_path = bulk_config.resolve("report.output_dir") / "trenbolone.md"
    dossier_path = bulk_config.resolve("report.dossier_dir") / "trenbolone.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    dossier_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("untracked", encoding="utf-8")
    dossier_path.write_text("{}", encoding="utf-8")
    builder = FakeBuilder(output_dir=bulk_config.resolve("report.output_dir"))
    with open_retriever(bulk_config, embedder) as retriever:
        stats = make_runner(bulk_config, embedder, retriever, builder=builder).run(fresh=True)
    assert builder.built == []
    assert stats.conflicts == 1
    assert report_path.read_text(encoding="utf-8") == "untracked"


def test_the_plan_it_announces_is_the_work_it_does(bulk_config, embedder, workspace):
    """A run that says "N to generate" must generate N, or the log is worthless."""
    seed_corpus(bulk_config, embedder, workspace)
    lines: list[str] = []
    builder = FakeBuilder(output_dir=bulk_config.resolve("report.output_dir"))
    with open_retriever(bulk_config, embedder) as retriever:
        runner = make_runner(bulk_config, embedder, retriever, builder=builder)
        runner.log = lines.append
        stats = runner.run()
    plan = next(line for line in lines if line.startswith("[plan]"))
    assert f"{stats.written} to generate" in plan
    assert len(builder.built) == stats.written


def test_an_edited_report_file_is_protected(bulk_config, embedder, workspace):
    seed_corpus(bulk_config, embedder, workspace)
    with open_retriever(bulk_config, embedder) as retriever:
        make_runner(bulk_config, embedder, retriever).run()
        report_path = bulk_config.resolve("report.output_dir") / "trenbolone.md"
        report_path.write_text("hand edited", encoding="utf-8")
        builder = FakeBuilder(output_dir=bulk_config.resolve("report.output_dir"))
        stats = make_runner(bulk_config, embedder, retriever, builder=builder).run(fresh=True)
    assert builder.built == []
    assert report_path.read_text(encoding="utf-8") == "hand edited"
    assert stats.conflicts == 1
    assert load_ledger(bulk_config.resolve("bulk.ledger"))["trenbolone"]["status"] == "conflict"


def test_an_edited_dossier_is_protected(bulk_config, embedder, workspace):
    seed_corpus(bulk_config, embedder, workspace)
    with open_retriever(bulk_config, embedder) as retriever:
        make_runner(bulk_config, embedder, retriever).run()
        dossier_path = bulk_config.resolve("report.dossier_dir") / "trenbolone.json"
        dossier_path.write_text("hand edited", encoding="utf-8")
        builder = FakeBuilder(output_dir=bulk_config.resolve("report.output_dir"))
        stats = make_runner(bulk_config, embedder, retriever, builder=builder).run()
    assert builder.built == []
    assert dossier_path.read_text(encoding="utf-8") == "hand edited"
    assert stats.conflicts == 1


def test_existing_outputs_without_a_ledger_are_protected(bulk_config, embedder, workspace):
    seed_corpus(bulk_config, embedder, workspace)
    report_path = bulk_config.resolve("report.output_dir") / "trenbolone.md"
    dossier_path = bulk_config.resolve("report.dossier_dir") / "trenbolone.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    dossier_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("untracked report", encoding="utf-8")
    dossier_path.write_text("{}", encoding="utf-8")
    builder = FakeBuilder(output_dir=bulk_config.resolve("report.output_dir"))
    with open_retriever(bulk_config, embedder) as retriever:
        stats = make_runner(bulk_config, embedder, retriever, builder=builder).run()
    assert builder.built == []
    assert stats.conflicts == 1


def test_a_later_failure_does_not_erase_successful_resume_hashes(
    bulk_config, embedder, workspace
):
    seed_corpus(bulk_config, embedder, workspace)
    with open_retriever(bulk_config, embedder) as retriever:
        make_runner(bulk_config, embedder, retriever).run()
        ledger_path = bulk_config.resolve("bulk.ledger")
        with ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "slug": "trenbolone", "status": "failed", "error": "later failure"
            }) + "\n")
        assert load_ledger(ledger_path)["trenbolone"]["status"] == "failed"
        assert load_successful_entries(ledger_path)["trenbolone"]["status"] == "written"
        builder = FakeBuilder(output_dir=bulk_config.resolve("report.output_dir"))
        stats = make_runner(bulk_config, embedder, retriever, builder=builder).run()
    assert builder.built == []
    assert stats.skipped_current == 1


def test_an_incomplete_output_pair_is_protected(bulk_config, embedder, workspace):
    seed_corpus(bulk_config, embedder, workspace)
    report_path = bulk_config.resolve("report.output_dir") / "trenbolone.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("orphan", encoding="utf-8")
    builder = FakeBuilder(output_dir=bulk_config.resolve("report.output_dir"))
    with open_retriever(bulk_config, embedder) as retriever:
        stats = make_runner(bulk_config, embedder, retriever, builder=builder).run()
    assert builder.built == []
    assert stats.conflicts == 1


def test_a_legacy_markdown_only_hash_still_resumes(bulk_config, embedder, workspace):
    seed_corpus(bulk_config, embedder, workspace)
    with open_retriever(bulk_config, embedder) as retriever:
        make_runner(bulk_config, embedder, retriever).run()
        ledger_path = bulk_config.resolve("bulk.ledger")
        written = load_successful_entries(ledger_path)["trenbolone"]
        written.pop("dossier_sha256")
        written.pop("hash_format")
        ledger_path.write_text(json.dumps(written) + "\n", encoding="utf-8")
        builder = FakeBuilder(output_dir=bulk_config.resolve("report.output_dir"))
        stats = make_runner(bulk_config, embedder, retriever, builder=builder).run()
    assert builder.built == []
    assert stats.skipped_current == 1


# -- ledger and failures ---------------------------------------------------
def test_a_truncated_ledger_line_is_tolerated(workspace):
    path = workspace / "ledger.jsonl"
    path.write_text(
        json.dumps({"slug": "a", "status": "written"}) + "\n" + '{"slug": "b", "stat',
        encoding="utf-8",
    )
    ledger = load_ledger(path)
    assert set(ledger) == {"a"}, "a run killed mid-write must not lose the whole ledger"


def test_the_last_entry_per_slug_wins(workspace):
    path = workspace / "ledger.jsonl"
    path.write_text(
        json.dumps({"slug": "a", "status": "failed"}) + "\n"
        + json.dumps({"slug": "a", "status": "written"}) + "\n",
        encoding="utf-8",
    )
    assert load_ledger(path)["a"]["status"] == "written"


def test_one_failing_compound_does_not_stop_the_run(bulk_config, embedder, workspace):
    seed_corpus(bulk_config, embedder, workspace)
    bulk_config.data["bulk"]["evidence_floor"] = {"min_items": 0, "min_distinct_sources": 0}
    builder = FakeBuilder(fail_on={"selank"}, output_dir=bulk_config.resolve("report.output_dir"))
    with open_retriever(bulk_config, embedder) as retriever:
        stats = make_runner(bulk_config, embedder, retriever, builder=builder).run()

    assert stats.failed == 1
    assert stats.written == 1
    ledger = load_ledger(bulk_config.resolve("bulk.ledger"))
    assert ledger["selank"]["status"] == "failed"
    assert "model server unreachable" in ledger["selank"]["error"]


def test_consecutive_failures_abort_the_run(bulk_config, embedder, workspace):
    """A dead Ollama should stop, not burn through the catalog."""
    seed_corpus(bulk_config, embedder, workspace)
    bulk_config.data["bulk"]["evidence_floor"] = {"min_items": 0, "min_distinct_sources": 0}
    bulk_config.data["bulk"]["abort_after_consecutive_failures"] = 1
    builder = FakeBuilder(fail_on={"trenbolone", "selank"},
                          output_dir=bulk_config.resolve("report.output_dir"))
    with open_retriever(bulk_config, embedder) as retriever:
        stats = make_runner(bulk_config, embedder, retriever, builder=builder).run()

    assert stats.failed == 1, "the breaker must fire before the second compound"
    assert len(builder.built) == 1


def test_the_fingerprint_changes_with_the_writer_model(bulk_config, embedder, workspace):
    seed_corpus(bulk_config, embedder, workspace)
    manifest = load_manifest(bulk_config.manifest_path)
    before = corpus_fingerprint(bulk_config, manifest)
    bulk_config.data["generation"]["writer_model"] = "some-other-model"
    assert corpus_fingerprint(bulk_config, manifest) != before


def test_the_ledger_records_what_metadata_each_compound_produced(
    bulk_config, embedder, workspace
):
    """A run of hundreds has to be triageable for metadata without opening a report.

    "14 items" and "14 items, none of them esters" are different outcomes and
    only one is worth investigating, so the breakdown is recorded per compound
    rather than only a total.
    """
    seed_corpus(bulk_config, embedder, workspace)
    bulk_config.data["bulk"]["evidence_floor"] = {"min_items": 0, "min_distinct_sources": 0}
    with open_retriever(bulk_config, embedder) as retriever:
        stats = make_runner(bulk_config, embedder, retriever).run()

    ledger = load_ledger(bulk_config.resolve("bulk.ledger"))
    written = [entry for entry in ledger.values() if entry["status"] == "written"]
    assert written
    for entry in written:
        assert entry["metadata_items"] == 4
        assert entry["metadata_rejected"] == 3
        assert entry["metadata_fields"] == {"esters": 1, "reported_dosing": 1}
        assert entry["metadata_error"] is None
        # The prose-quality numbers TODO item 9 needs the run to answer with.
        # Recorded whatever their value, so "the run says whether the mitigation
        # was enough" is true of the ledger rather than of 138 dossiers.
        for key in (
            "repeated_subsection_titles",
            "near_duplicate_subsection_titles",
            "transcribed_sections",
            # The audience-leak guard's number. It reached the dossier and not
            # the ledger, alone among the five, so the one guard whose whole
            # purpose is catching PED.md in the prose was the one that could not
            # be triaged from the run's own index.
            "max_audience_overlap_words",
        ):
            assert isinstance(entry[key], int)
        assert isinstance(entry["max_verbatim_ratio"], float)

    assert stats.metadata_items == 4 * len(written)
    assert stats.compounds_with_esters == len(written)
    assert stats.compounds_with_dosing == len(written)
    assert stats.metadata_failed == 0


def test_a_compound_whose_metadata_failed_is_counted_separately(
    bulk_config, embedder, workspace
):
    """The report was still written. A run must not report that as an unqualified
    success, or two hundred drafts with empty frontmatter look like two hundred
    good ones."""
    seed_corpus(bulk_config, embedder, workspace)
    bulk_config.data["bulk"]["evidence_floor"] = {"min_items": 0, "min_distinct_sources": 0}

    class BrokenMetadata(FakeBuilder):
        def build(self, drug, aliases=(), *, slug=None):
            report = super().build(drug, aliases, slug=slug)
            report.stats["metadata_error"] = "ModelError: ollama went away"
            report.stats["metadata_items"] = 0
            report.metadata = StructuredMetadata(error="ModelError: ollama went away")
            return report

    builder = BrokenMetadata(output_dir=bulk_config.resolve("report.output_dir"))
    with open_retriever(bulk_config, embedder) as retriever:
        stats = make_runner(bulk_config, embedder, retriever, builder=builder).run()

    assert stats.written > 0, "the drafts are still the deliverable"
    assert stats.failed == 0
    assert stats.metadata_failed == stats.written
    entry = next(iter(load_ledger(bulk_config.resolve("bulk.ledger")).values()))
    assert entry["metadata_error"].startswith("ModelError")


def test_the_fingerprint_changes_with_the_dense_backend(bulk_config, embedder, workspace):
    """Which backend scored a document is part of what produced the report.

    The two dense backends resolve tied documents differently, and RRF turns a
    tie into a real difference: measured across three compounds, 6 of 48
    retrieval windows changed membership. So a corpus generated half on each is
    not one corpus, and without this it would be indistinguishable -- the ledger
    and the frontmatter both record the fingerprint, and neither records the
    backend.

    `storage.dense_backend` sits under `storage` rather than `retrieval`
    precisely so it can be fingerprinted deliberately here rather than dragging
    the whole retrieval block's other knobs along with it.
    """
    seed_corpus(bulk_config, embedder, workspace)
    manifest = load_manifest(bulk_config.manifest_path)

    bulk_config.data.setdefault("storage", {})["dense_backend"] = "qdrant"
    before = corpus_fingerprint(bulk_config, manifest)

    bulk_config.data["storage"]["dense_backend"] = "matrix"

    assert corpus_fingerprint(bulk_config, manifest) != before

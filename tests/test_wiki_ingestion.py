"""Wiki parsing and policy.

Each test here corresponds to a way a naive markdown parser silently loses this
source: reddit's no-space headings, CRLF, headingless pages, a bold key/value
shape that also appears in prose, and commerce hiding inside a reference page.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from dmm.ingestion.chunker import chunk_document
from dmm.ingestion.wiki_loader import (
    WikiLoader,
    WikiPolicy,
    extract_metadata,
    normalize,
    parse_page,
    scrub_commerce,
    split_references,
)

from tests.conftest import ingest, open_retriever, write_transcript

POLICY_YAML = """
version: 1
subreddit: steroids
root: {root}
default: include
strict: true
exclude:
  - path: reports/**
    reason: personal cycle report
  - path: junk
    reason: navigation stub
metadata_block:
  - trenbolone
metadata_synonyms:
  active_life: ["Active Life", "Active life"]
  anabolic_androgenic_ratio: ["Anabolic/Androgenic ratio"]
tables:
  default: rows
"""


def write_page(root: Path, page: str, content: str, *, revision: int = 1700000000) -> Path:
    path = root / f"{page}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "kind": "wikipage",
                "data": {
                    "content_md": content,
                    "content_html": "<div>ignored</div>",
                    "revision_date": revision,
                    "revision_id": "rev-1",
                },
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def wiki_root(workspace: Path) -> Path:
    """Every policy exclude rule has something to match, so `strict` stays quiet.

    The one test that targets strict mode uses a bare directory instead.
    """
    root = workspace / "wiki"
    write_page(root, "reports/someuser", "#Log\n\nMy personal cycle log goes here.")
    write_page(root, "junk", "#Junk\n\nNavigation links only, nothing useful.")
    return root


@pytest.fixture
def policy(workspace: Path, wiki_root: Path) -> WikiPolicy:
    path = workspace / "config" / "wiki_sources.yaml"
    path.write_text(POLICY_YAML.format(root=str(wiki_root).replace("\\", "/")), encoding="utf-8")
    return WikiPolicy.load(path)


# -- parsing ---------------------------------------------------------------
def test_reddit_headings_without_a_space_are_recognised(policy):
    """A CommonMark regex matches 27 of 110 pages; the relaxed one matches 102."""
    groups, _, _, _ = parse_page("x", "#Title\n\nBody one.\n\n##Sub\n\nBody two.", policy)
    labels = [group.label for group in groups]
    assert labels == ["Title", "Title > Sub"]


def test_crlf_never_reaches_a_unit(policy):
    groups, metadata, _, _ = parse_page(
        "trenbolone", "#Title\r\n\r\n**Active Life:** 2-3 days\r\n\r\nBody text here.\r\n", policy
    )
    assert all("\r" not in unit.text for group in groups for unit in group.units)
    assert metadata["active_life"] == "2-3 days", "a trailing CR would corrupt this value"


def test_a_page_with_no_heading_still_produces_units(policy):
    groups, _, _, _ = parse_page("x", "Just prose with no heading at all.\n\nA second paragraph.", policy)
    assert len(groups) == 1
    assert groups[0].label == "overview"
    assert len(groups[0].units) == 2


def test_heading_path_survives_a_skipped_level(policy):
    page = "#One\n\nFirst body paragraph.\n\n###Three\n\nSecond body paragraph."
    groups, _, _, _ = parse_page("x", page, policy)
    assert groups[-1].metadata["heading_path"] == ["One", "Three"]


def test_reddit_markup_is_normalised():
    text = normalize("See [the guide](/r/steroids/wiki/x) and ask /u/someone in /r/steroids.")
    assert "/u/" not in text
    assert "/r/steroids" not in text
    assert "the guide" in text


def test_references_detach_from_the_body(policy):
    body, refs = split_references("#T\n\nClaim text.\n\n#References\n\n1. *A paper, 1989*\n2. *Another*")
    assert "Claim text." in body
    assert "A paper" not in body
    assert len(refs) == 2


def test_commerce_is_scrubbed_at_line_level_not_by_dropping_the_page():
    text = (
        "The lipid panel costs about a hundred dollars.\n"
        '**Use discount code "WIKI" for 15% off of your total order**.\n'
        "ALT and AST are the primary hepatic markers."
    )
    cleaned, removed = scrub_commerce(text)
    assert "discount code" not in cleaned
    assert "hepatic markers" in cleaned, "the reference content must survive"
    assert len(removed) == 1


def test_metadata_block_parses_into_normalised_keys(policy):
    _, metadata, _, _ = parse_page(
        "trenbolone",
        "#Trenbolone Acetate\n\n**Active life:** 2-3 days\n\n**Anabolic/Androgenic ratio:** 500/500\n\n##Use\n\nText.",
        policy,
    )
    assert metadata == {"active_life": "2-3 days", "anabolic_androgenic_ratio": "500/500"}


def test_metadata_extraction_rejects_a_sentence_masquerading_as_a_key():
    """Without a shape constraint this captures 400-character dosing sentences."""
    line = (
        "**Dosing should start at 12.5mg once or twice per week and titrate up "
        "accordingly until high E2 sides are reduced.:** value"
    )
    assert extract_metadata(line, {}) == {}


def test_metadata_extraction_only_runs_on_allowed_pages(policy):
    """Cycle reports use the same bold key shape for **Height** and **Starting weight**."""
    page = "#Log\n\n**Height**: 6'4\"\n\n**Starting weight**: 220lbs\n\nBody."
    _, metadata, _, _ = parse_page("some_cycle_log", page, policy)
    assert metadata == {}


def test_tables_become_one_retrievable_unit_per_row(policy):
    page = (
        "#List\n\n"
        "\tCompound | Androgenic | Anabolic\n"
        ":---|:---|:---\n"
        "Anadrol | 45 | 320\n"
        "Anavar | 24 | 322\n"
    )
    groups, _, _, _ = parse_page("compounds/list", page, policy)
    rows = [unit for group in groups for unit in group.units if unit.meta.get("kind") == "table_row"]
    assert len(rows) == 2
    assert "Compound: Anadrol" in rows[0].text
    assert "Androgenic: 45" in rows[0].text


def test_a_long_page_splits_by_heading_not_into_one_blob(policy):
    page = "".join(f"#SECTION {i}\n\n{'Dense peptide prose. ' * 60}\n\n" for i in range(8))
    groups, _, _, _ = parse_page("datbtrue", page, policy)
    assert len(groups) == 8


# -- policy ----------------------------------------------------------------
def test_policy_excludes_by_recursive_glob(policy, wiki_root):
    write_page(wiki_root, "anavar", "#Anavar\n\nProse about oxandrolone here.")

    loader = WikiLoader(policy)
    kept = {document.metadata["wiki_path"] for _, document, _ in loader.iter_documents() if document}
    assert kept == {"anavar"}
    excluded = {d["path"] for d in loader.decisions if d["disposition"] == "exclude"}
    assert excluded == {"reports/someuser", "junk"}


def test_strict_mode_catches_a_rule_that_matches_nothing(policy, workspace):
    """A typo in an exclude glob would otherwise silently re-admit those pages."""
    bare = workspace / "bare-wiki"
    write_page(bare, "anavar", "#Anavar\n\nProse about oxandrolone here.")
    policy.root = bare
    with pytest.raises(ValueError, match="match no page on disk"):
        list(WikiLoader(policy).iter_documents())


def test_the_decision_report_records_kept_pages_too(policy, wiki_root, workspace):
    write_page(wiki_root, "anavar", "#Anavar\n\nProse about oxandrolone here.")
    report = workspace / "wiki-report.json"
    loader = WikiLoader(policy, report_path=report)
    list(loader.iter_documents())

    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["included"] == 1
    assert payload["excluded"] == 2
    included = [row for row in payload["decisions"] if row["disposition"] == "include"]
    assert included[0]["path"] == "anavar"
    assert included[0]["units"] >= 1


def test_an_empty_page_is_excluded_not_indexed(policy, wiki_root):
    write_page(wiki_root, "anavar", "#Anavar\n\nProse about oxandrolone here.")
    write_page(wiki_root, "blank", "")
    documents = [d for _, d, _ in WikiLoader(policy).iter_documents() if d]
    assert len(documents) == 1


# -- end to end ------------------------------------------------------------
@pytest.fixture
def wiki_config(config, workspace, wiki_root, policy):
    config.data["corpus"]["index_wiki"] = True
    config.data["corpus"]["wiki_dir"] = str(wiki_root)
    config.data["corpus"]["wiki_policy"] = str(workspace / "config" / "wiki_sources.yaml")
    return config


def test_wiki_chunks_carry_wiki_provenance(wiki_config, embedder, workspace, wiki_root):
    write_page(wiki_root, "anavar", "#Anavar\n\n##Side Effects\n\nOxandrolone raises liver enzymes.")
    write_transcript(workspace / "transcripts", "v1", "Talk", ["Unrelated content here. " * 6])
    ingest(wiki_config, embedder)

    with open_retriever(wiki_config, embedder) as retriever:
        run = retriever.retrieve(["oxandrolone liver enzymes"])

    item = next(i for i in run.evidence if i.payload.get("source_type") == "wiki")
    provenance = item.provenance()
    assert provenance["source_id"] == "wiki:steroids/anavar"
    assert provenance["wiki_path"] == "anavar"
    assert provenance["heading_path"] == ["Anavar", "Side Effects"]
    assert provenance["revision_date"]
    assert "timestamp_start" not in provenance
    assert item.payload["locator"] == "Anavar > Anavar > Side Effects"


def test_all_three_source_types_coexist(wiki_config, embedder, workspace, wiki_root):
    from tests.test_catalog_ingestion import TREN, write_catalog

    write_page(wiki_root, "trenbolone", "#Trenbolone\n\n**Active life:** 2-3 days\n\nProse about tren.")
    write_catalog(workspace / "catalog", [TREN])
    wiki_config.data["corpus"]["index_catalog"] = True
    write_transcript(workspace / "transcripts", "v1", "Tren", ["Trenbolone discussion here. " * 6])

    stats = ingest(wiki_config, embedder)
    assert set(stats.by_type) == {"transcript", "catalog", "wiki"}

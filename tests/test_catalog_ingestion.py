"""Catalog as a corpus source: shaping, provenance, and multi-source ingestion."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dmm.ingestion.catalog_loader import CatalogLoader, compound_document, stack_document
from dmm.ingestion.chunker import chunk_document, embedding_text
from dmm.ingestion.indexer import load_manifest
from dmm.retrieval.store import chunk_store, open_client

from tests.conftest import ScriptedLLM, ingest, open_retriever, write_transcript

CHUNKING = dict(chunk_size=1400, chunk_overlap=400, min_chunk_chars=120, context_chars=500)

TREN = {
    "id": "cx-1", "slug": "trenbolone", "name": "Trenbolone",
    "category": "Anabolic Steroids", "subcategory": "19-Nortestosterone Derivatives",
    "aliases": ["Tren", "Parabolan"], "attributes": ["Injectable"],
    "use": "Very potent AAS with strong anabolic effects.",
    "mechanism": "Very high androgen-receptor binding affinity and progestogenic activity.",
    "dosage": "Lower range: 30-75 mg/week.",
    "sideEffects": "Severe HDL suppression and blood-pressure increases.",
}
SELANK = {"id": "cx-2", "slug": "selank", "name": "Selank", "category": "Peptides",
          "use": "Anxiolytic.", "mechanism": "Tuftsin analogue."}
SELANK_KIT = {"id": "cx-3", "slug": "selank-aerosol-kit", "name": "Selank Aerosol Kit",
              "category": "Peptides", "variantOf": "selank",
              "use": "The intranasal kit the main Selank entry refers to.",
              "attributes": ["Aerosol Spray"]}
STACK = {"slug": "immune", "title": "Immune Recovery Protocol", "dek": "Getting over it faster.",
         "category": "Recovery",
         "paragraphs": ["KPV is a direct NF-kB inhibitor and your first line.",
                        "BPC-157 accelerates tissue repair in the gut lining."]}


def write_catalog(directory: Path, compounds, stacks=(), categories=("Peptides",)) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "compounds.json").write_text(json.dumps(list(compounds)), encoding="utf-8")
    (directory / "stacks.json").write_text(json.dumps(list(stacks)), encoding="utf-8")
    (directory / "categories.json").write_text(json.dumps(list(categories)), encoding="utf-8")
    return directory


@pytest.fixture
def catalog_config(config, workspace):
    """Transcripts plus a small catalog."""
    write_catalog(workspace / "catalog", [TREN, SELANK, SELANK_KIT], [STACK])
    config.data["corpus"]["catalog_dir"] = str(workspace / "catalog")
    config.data["corpus"]["index_catalog"] = True
    return config


def test_knowledge_fields_become_labelled_units():
    document = compound_document(TREN, Path("compounds.json"), {})
    unit_ids = [unit.id for unit in document.groups[0].units]
    assert unit_ids == ["use", "mechanism", "dosage", "sideEffects"]
    assert document.groups[0].units[1].text.startswith("Mechanism: ")


def test_a_terse_record_stays_one_chunk():
    document = compound_document(TREN, Path("compounds.json"), {})
    chunks = chunk_document(document, **CHUNKING)
    assert len(chunks) == 1
    assert "Very high androgen-receptor binding" in chunks[0].text


def test_the_embedding_header_names_the_compound():
    """A catalog mechanism sentence often never repeats the compound's name."""
    document = compound_document(TREN, Path("compounds.json"), {})
    chunk = chunk_document(document, **CHUNKING)[0]
    header = embedding_text(chunk)
    assert header.startswith("Trenbolone (Anabolic Steroids)")
    assert "Tren, Parabolan" in header


def test_catalog_chunks_carry_no_transcript_fields():
    document = compound_document(TREN, Path("compounds.json"), {})
    payload = chunk_document(document, **CHUNKING)[0].payload()
    assert payload["source_type"] == "catalog"
    assert payload["slug"] == "trenbolone"
    assert payload["category"] == "Anabolic Steroids"
    for absent in ("timestamp_start", "start_seconds", "segment_start_id", "video_id"):
        assert absent not in payload, f"a catalog chunk must not carry {absent}"


def test_a_variant_is_indexed_under_its_parent():
    by_slug = {"selank": SELANK}
    document = compound_document(SELANK_KIT, Path("compounds.json"), by_slug)
    assert document.metadata["variant_of"] == "selank"
    assert "Selank" in document.drugs, "the parent's name must be an entity term for the variant"
    assert document.groups[0].embed_header.startswith("Selank, Selank Aerosol Kit")


def test_a_record_with_no_knowledge_is_skipped():
    assert compound_document({"slug": "x", "name": "X"}, Path("c.json"), {}) is None


def test_stack_articles_become_paragraph_units():
    document = stack_document(STACK, Path("stacks.json"))
    assert document.source_type == "catalog_stack"
    assert document.source_id == "catalog:stack/immune"
    assert len(document.groups[0].units) == 2
    assert document.groups[0].units[0].meta["paragraph_index"] == 0


def test_loader_reports_a_missing_catalog_instead_of_raising(tmp_path):
    results = list(CatalogLoader(tmp_path / "nope").iter_documents())
    assert len(results) == 1
    _, document, error = results[0]
    assert document is None
    assert "catalog not built" in error


def test_catalog_and_transcripts_index_together(catalog_config, embedder, workspace):
    write_transcript(workspace / "transcripts", "v1", "Tren talk", ["Trenbolone is potent. " * 6])
    stats = ingest(catalog_config, embedder)

    assert stats.by_type["transcript"] > 0
    assert stats.by_type["catalog"] == 3
    assert stats.by_type["catalog_stack"] == 1

    manifest = load_manifest(catalog_config.manifest_path)
    assert "catalog:trenbolone" in manifest["sources"]
    assert manifest["sources"]["catalog:trenbolone"]["source_type"] == "catalog"
    assert "v1" in manifest["sources"]


def test_multi_source_ingestion_is_idempotent(catalog_config, embedder, workspace):
    write_transcript(workspace / "transcripts", "v1", "Tren talk", ["Trenbolone is potent. " * 6])
    first = ingest(catalog_config, embedder)
    second = ingest(catalog_config, embedder)

    assert second.sources_indexed == 0
    assert second.chunks_embedded == 0
    assert second.chunks_total == first.chunks_total


def test_an_edited_catalog_record_reindexes_only_itself(catalog_config, embedder, workspace):
    write_transcript(workspace / "transcripts", "v1", "Tren talk", ["Trenbolone is potent. " * 6])
    ingest(catalog_config, embedder)

    changed = {**TREN, "mechanism": "Completely rewritten mechanism about mineralocorticoid receptors."}
    write_catalog(workspace / "catalog", [changed, SELANK, SELANK_KIT], [STACK])
    stats = ingest(catalog_config, embedder)

    assert stats.sources_indexed == 1, "only the edited record should reindex"

    client = open_client(catalog_config)
    try:
        store = chunk_store(client, catalog_config)
        texts = " ".join(p.get("text", "") for p in store.fetch(list(store.known_ids())).values())
    finally:
        client.close()
    assert "mineralocorticoid" in texts
    assert "androgen-receptor binding affinity" not in texts


def test_deleting_one_source_type_leaves_the_others_untouched(catalog_config, embedder, workspace):
    """A bad delete filter could wipe the transcript corpus."""
    write_transcript(workspace / "transcripts", "v1", "Tren talk", ["Trenbolone is potent. " * 6])
    ingest(catalog_config, embedder)

    client = open_client(catalog_config)
    try:
        store = chunk_store(client, catalog_config)
        before = store.count()
        store.delete_by_source("catalog:trenbolone")
        after = store.count()
        remaining = {p.get("source_id") for p in store.fetch(list(store.known_ids())).values()}
    finally:
        client.close()

    assert after < before
    assert "v1" in remaining, "deleting a catalog record must not touch transcripts"
    assert "catalog:selank" in remaining
    assert "catalog:trenbolone" not in remaining


def test_turning_the_catalog_off_removes_its_chunks(catalog_config, embedder, workspace):
    write_transcript(workspace / "transcripts", "v1", "Tren talk", ["Trenbolone is potent. " * 6])
    ingest(catalog_config, embedder)

    catalog_config.data["corpus"]["index_catalog"] = False
    stats = ingest(catalog_config, embedder)

    assert stats.sources_removed == 4
    assert "catalog" not in stats.by_type


def test_catalog_evidence_is_retrievable_with_full_provenance(catalog_config, embedder, workspace):
    write_transcript(workspace / "transcripts", "v1", "Unrelated", ["Something else entirely. " * 6])
    ingest(catalog_config, embedder)

    with open_retriever(catalog_config, embedder) as retriever:
        run = retriever.retrieve(["trenbolone progestogenic activity"])

    item = next(i for i in run.evidence if i.payload.get("source_type") == "catalog")
    provenance = item.provenance()
    assert provenance["source_id"] == "catalog:trenbolone"
    assert provenance["source_type"] == "catalog"
    assert provenance["slug"] == "trenbolone"
    assert provenance["locator"] == "Trenbolone > compound catalog"
    assert "timestamp_start" not in provenance

"""Ingestion: idempotency, change detection, and surviving provenance."""

from __future__ import annotations

import json

from dmm.ingestion.indexer import Indexer, load_indexes, load_manifest
from dmm.retrieval.store import chunk_store, open_client

from tests.conftest import BlindEmbedder, ScriptedLLM, write_transcript


def run_ingest(config, embedder, **kwargs):
    indexer = Indexer(config, embedder=embedder, llm=ScriptedLLM(), log=lambda message: None)
    try:
        return indexer.ingest(**kwargs)
    finally:
        indexer.close()


def count_chunks(config) -> int:
    client = open_client(config)
    try:
        return chunk_store(client, config).count()
    finally:
        client.close()


def test_ingestion_is_idempotent(config, embedder, workspace):
    write_transcript(
        workspace / "transcripts", "v1", "Metformin", ["Metformin lowers hepatic glucose output. " * 4]
    )
    write_transcript(
        workspace / "transcripts", "v2", "Trenbolone", ["Trenbolone binds the androgen receptor. " * 4]
    )

    first = run_ingest(config, embedder)
    after_first = count_chunks(config)
    assert after_first == first.chunks_total > 0

    second = run_ingest(config, embedder)
    after_second = count_chunks(config)

    assert after_second == after_first, "re-running ingestion must not duplicate records"
    assert second.sources_unchanged == 2
    assert second.sources_indexed == 0
    assert second.chunks_embedded == 0, "unchanged transcripts must not be re-embedded"


def test_changed_transcript_is_reindexed_without_leaving_stale_chunks(config, embedder, workspace):
    path = write_transcript(
        workspace / "transcripts", "v1", "Metformin", ["Original wording about glucose. " * 4]
    )
    run_ingest(config, embedder)
    original_count = count_chunks(config)

    write_transcript(
        workspace / "transcripts",
        "v1",
        "Metformin",
        ["Completely rewritten wording about lactate instead. " * 4],
    )
    stats = run_ingest(config, embedder)

    assert stats.sources_indexed == 1
    assert count_chunks(config) == original_count, "old chunks for an edited transcript must be replaced"

    client = open_client(config)
    try:
        store = chunk_store(client, config)
        texts = " ".join(
            payload.get("text", "") for payload in store.fetch(list(store.known_ids())).values()
        )
    finally:
        client.close()
    assert "lactate" in texts
    assert "Original wording" not in texts


def test_removed_transcript_is_dropped_from_the_index(config, embedder, workspace):
    write_transcript(workspace / "transcripts", "v1", "One", ["First video content here. " * 4])
    path = write_transcript(workspace / "transcripts", "v2", "Two", ["Second video content here. " * 4])
    run_ingest(config, embedder)
    both = count_chunks(config)

    path.unlink()
    stats = run_ingest(config, embedder)

    assert stats.sources_removed == 1
    assert count_chunks(config) < both


def test_provenance_survives_indexing(config, embedder, workspace):
    write_transcript(
        workspace / "transcripts",
        "vabc",
        "Hematocrit talk",
        ["Testosterone raises hematocrit over time. " * 4, "Donating blood is discussed. " * 4],
        drugs=["testosterone"],
    )
    run_ingest(config, embedder)

    client = open_client(config)
    try:
        store = chunk_store(client, config)
        payloads = list(store.fetch(list(store.known_ids())).values())
    finally:
        client.close()

    assert payloads
    payload = payloads[0]
    assert payload["source_id"] == "vabc"
    assert payload["transcript_sha256"]
    assert payload["transcript_path"].endswith("vabc.json")
    assert payload["timestamp_start"] and payload["timestamp_end"]
    assert payload["segment_start_id"].startswith("S")
    assert payload["url"].endswith("vabc")
    assert payload["text"], "the original transcript text must be stored, not just a vector"


def test_known_asr_misspellings_are_corrected_before_indexing(config, embedder, workspace):
    """`trembolone` never reaches the chunk store, or a quotation built from it.

    Whisper's spelling of these compound names reached published reports --
    21 accepted `trembolone` dosing quotations, 11 `ketoifen` -- so the
    correction has to land before chunking, not merely in a report-time
    display step, or the misspelling stays what retrieval indexes and what a
    grounded span quotes.
    """
    write_transcript(
        workspace / "transcripts",
        "vasr",
        "Trembolone talk",
        ["Trembolone is dosed weekly, and ketoifen helps with appetite. " * 3],
    )
    run_ingest(config, embedder)

    client = open_client(config)
    try:
        store = chunk_store(client, config)
        payloads = list(store.fetch(list(store.known_ids())).values())
    finally:
        client.close()

    assert payloads
    text = payloads[0]["text"]
    assert "trembolone" not in text.lower()
    assert "ketoifen" not in text.lower()
    assert "Trenbolone is dosed weekly, and ketotifen helps" in text


def test_the_sha256_used_for_change_detection_is_unaffected_by_correction(
    config, embedder, workspace
):
    """The correction never earns a source a false "changed" the next run.

    `document.sha256` is computed from the file on disk, before correction --
    otherwise every source with a misspelling in it would look permanently
    "changed" and never settle into `sources_unchanged`.
    """
    write_transcript(
        workspace / "transcripts", "vasr2", "Trembolone talk",
        ["Trembolone is a common performance compound. " * 3],
    )
    run_ingest(config, embedder)
    second = run_ingest(config, embedder)
    assert second.sources_unchanged == 1
    assert second.sources_indexed == 0


def test_manifest_records_settings_and_reindexes_when_chunking_changes(config, embedder, workspace):
    write_transcript(workspace / "transcripts", "v1", "A", ["Some content about AMPK signalling. " * 6])
    run_ingest(config, embedder)

    manifest = load_manifest(config.manifest_path)
    assert manifest["settings"]["chunk_size"] == config.get("chunking.chunk_size")
    assert "v1" in manifest["sources"]
    assert manifest["sources"]["v1"]["sha256"]

    config.data["chunking"]["chunk_size"] = 150
    stats = run_ingest(config, embedder)
    assert stats.sources_indexed == 1, "a chunking change must invalidate the existing index"


def test_lexical_index_is_built_alongside_the_vectors(config, embedder, workspace):
    write_transcript(
        workspace / "transcripts", "v1", "Markers", ["The speaker mentioned IGF-1 and HDL together. " * 4]
    )
    run_ingest(config, embedder)
    chunk_index, _ = load_indexes(config)
    assert chunk_index is not None
    assert len(chunk_index) > 0
    assert chunk_index.search("IGF-1", top_k=1)


def test_a_malformed_transcript_does_not_stop_the_run(config, embedder, workspace):
    write_transcript(workspace / "transcripts", "good", "Fine", ["Perfectly usable content here. " * 4])
    (workspace / "transcripts" / "broken.json").write_text("{not json", encoding="utf-8")

    stats = run_ingest(config, embedder)
    assert stats.sources_indexed == 1
    assert len(stats.errors) == 1
    assert "broken.json" in stats.errors[0]["path"]


def test_partial_run_does_not_delete_unvisited_transcripts(config, embedder, workspace):
    for index in range(3):
        write_transcript(
            workspace / "transcripts", f"v{index}", f"Video {index}", [f"Content number {index}. " * 6]
        )
    run_ingest(config, embedder)
    full = count_chunks(config)

    stats = run_ingest(config, embedder, limit=1)
    assert stats.sources_removed == 0
    assert count_chunks(config) == full
    assert len(load_manifest(config.manifest_path)["sources"]) == 3

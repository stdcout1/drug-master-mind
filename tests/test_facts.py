"""Atomic facts: splitting, provenance, caching, and retrievability."""

from __future__ import annotations

import json

import pytest

from dmm.ingestion.fact_extractor import FactCache, FactExtractor, fact_identifier
from dmm.ingestion.indexer import FACT_BM25_FILE, load_indexes
from dmm.retrieval.bm25 import BM25Index
from dmm.retrieval.store import fact_store, open_client

from tests.conftest import ScriptedLLM, ingest, open_retriever, write_transcript

COMPOUND_SENTENCE = (
    "Metformin may affect IGF-1, improves insulin sensitivity, and gastrointestinal "
    "adverse effects are common when treatment begins."
)

ATOMIC_FACTS = {
    "facts": [
        {"fact": "Metformin may affect IGF-1.", "entities": ["metformin", "IGF-1"], "category": "effect", "qualifier": "may"},
        {"fact": "Metformin improves insulin sensitivity.", "entities": ["metformin", "insulin sensitivity"], "category": "effect", "qualifier": ""},
        {
            "fact": "Gastrointestinal adverse effects are common when metformin is initiated.",
            "entities": ["metformin"],
            "category": "adverse_effect",
            "qualifier": "at initiation",
        },
    ]
}


def fact_llm(response=None):
    return ScriptedLLM([("Extract every medically", response or ATOMIC_FACTS)])


def enable_facts(config):
    config.data["facts"]["enabled"] = True
    config.data["facts"]["model"] = "test-model"


def test_a_compound_statement_becomes_separate_retrievable_facts(config, embedder, workspace):
    enable_facts(config)
    write_transcript(workspace / "transcripts", "v1", "Metformin talk", [COMPOUND_SENTENCE])
    stats = ingest(config, embedder, llm=fact_llm())

    assert stats.facts_total == 3, "independent claims must not be collapsed into one summary"

    client = open_client(config)
    try:
        store = fact_store(client, config)
        payloads = list(store.fetch(list(store.known_ids())).values())
    finally:
        client.close()

    statements = {payload["text"] for payload in payloads}
    assert "Metformin may affect IGF-1." in statements
    assert "Metformin improves insulin sensitivity." in statements


def test_facts_carry_provenance_back_to_the_chunk(config, embedder, workspace):
    enable_facts(config)
    write_transcript(workspace / "transcripts", "v1", "Metformin talk", [COMPOUND_SENTENCE])
    ingest(config, embedder, llm=fact_llm())

    client = open_client(config)
    try:
        store = fact_store(client, config)
        payloads = list(store.fetch(list(store.known_ids())).values())
    finally:
        client.close()

    payload = next(item for item in payloads if item["text"] == "Metformin may affect IGF-1.")

    assert payload["source_id"] == "v1"
    assert payload["chunk_id"]
    assert payload["source_text"], "a fact must retain the passage it was taken from"
    assert COMPOUND_SENTENCE.split(",")[0] in payload["source_text"]
    assert payload["timestamp_start"] == "00:00:00"
    assert payload["source_sha256"]
    assert payload["qualifier"] == "may"


def test_facts_are_retrievable_alongside_chunks(config, embedder, workspace):
    enable_facts(config)
    write_transcript(
        workspace / "transcripts",
        "v1",
        "Metformin talk",
        [COMPOUND_SENTENCE, "Then the discussion moved to other topics entirely. " * 3],
    )
    ingest(config, embedder, llm=fact_llm())

    with open_retriever(config, embedder) as retriever:
        run = retriever.retrieve(["metformin IGF-1"])

    kinds = {item.kind for item in run.evidence}
    assert "fact" in kinds
    assert "chunk" in kinds, "facts must supplement chunks, not replace them"


def test_extraction_is_cached_and_not_repeated(config, embedder, workspace):
    enable_facts(config)
    write_transcript(workspace / "transcripts", "v1", "Metformin talk", [COMPOUND_SENTENCE])

    first_llm = fact_llm()
    ingest(config, embedder, llm=first_llm)
    assert first_llm.call_count > 0

    second_llm = fact_llm()
    stats = ingest(config, embedder, llm=second_llm)
    assert second_llm.call_count == 0, "unchanged chunks must not be re-extracted"
    assert stats.facts_total == 3, "cached facts must still be counted and available"


def test_cache_is_invalidated_when_the_prompt_version_changes(config, embedder, workspace):
    enable_facts(config)
    write_transcript(workspace / "transcripts", "v1", "Metformin talk", [COMPOUND_SENTENCE])
    ingest(config, embedder, llm=fact_llm())

    config.data["facts"]["prompt_version"] = 2
    second_llm = fact_llm()
    ingest(config, embedder, llm=second_llm)
    assert second_llm.call_count > 0


def test_the_shipped_configuration_leaves_extraction_off():
    """The default this pins cost a day of GPU when it was the other way round.

    Extraction is one model call per chunk. With it enabled by default, an
    ordinary `ingest` to add a transcript silently began a multi-hour run. The
    test asserts the shipped files, not a fixture, because the fixture disables
    facts anyway and so cannot notice the default flipping back.
    """
    from pathlib import Path

    from dmm.config import DEFAULTS, load_config

    assert DEFAULTS["facts"]["enabled"] is False
    assert load_config(Path("config/pipeline.yaml")).get("facts.enabled") is False


def test_extraction_runs_only_when_a_run_asks_for_it(config, embedder, workspace):
    config.data["facts"]["enabled"] = False
    config.data["facts"]["model"] = "test-model"
    write_transcript(workspace / "transcripts", "v1", "Metformin talk", [COMPOUND_SENTENCE])

    llm = fact_llm()
    stats = ingest(config, embedder, llm=llm)
    assert llm.call_count == 0, "an ordinary ingest must not extract"
    assert stats.facts_total == 0

    llm = fact_llm()
    stats = ingest(config, embedder, llm=llm, extract_facts=True)
    assert llm.call_count > 0, "--facts must still extract"
    assert stats.facts_total == 3


def test_limit_advances_across_runs_instead_of_redoing_the_same_sources(
    config, embedder, workspace
):
    """The defect: --limit counted files walked, not sources worked on.

    `--facts --limit 25` walked past the same first 25 transcripts every run and
    stopped, so incremental extraction could never reach transcript 26 however
    many times it was invoked.
    """
    enable_facts(config)
    for index in range(6):
        write_transcript(
            workspace / "transcripts", f"v{index}", f"Talk {index}", [COMPOUND_SENTENCE]
        )

    extracted: set[str] = set()
    for _ in range(3):
        ingest(config, embedder, llm=fact_llm(), limit=2)
        manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
        extracted = {
            source_id
            for source_id, record in manifest["sources"].items()
            if record.get("facts_indexed")
        }

    assert extracted == {f"v{i}" for i in range(6)}, (
        f"three runs of limit=2 over six sources must finish them; got {sorted(extracted)}"
    )


def test_a_limited_run_does_not_forget_the_sources_it_skipped(config, embedder, workspace):
    """A run that stops early must not conclude that the rest were deleted."""
    config.data["facts"]["model"] = "test-model"
    for index in range(4):
        write_transcript(
            workspace / "transcripts", f"v{index}", f"Talk {index}", [COMPOUND_SENTENCE]
        )
    ingest(config, embedder)  # index everything, no facts

    # Now spend a budget of two on extraction. The other two are never reached.
    stats = ingest(config, embedder, llm=fact_llm(), extract_facts=True, limit=2)
    manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["sources"]) == 4, "an unvisited source must not be treated as deleted"
    assert sum(
        1 for record in manifest["sources"].values() if record.get("facts_indexed")
    ) == 2
    assert stats.facts_total == 6


def test_a_stale_fact_payload_is_rebuilt_without_re_extraction(config, embedder, workspace):
    """A fact snapshots its chunk's provenance, so a chunk payload change strands it.

    This happened for real: ingestion became multi-source, chunks gained
    source_type and locator, and every already-extracted fact kept describing
    the old shape because cached facts were counted but never re-upserted.
    Re-extracting is a day of GPU; rebuilding from cache is free.
    """
    from dmm.ingestion import indexer as indexer_module

    enable_facts(config)
    write_transcript(workspace / "transcripts", "v1", "Metformin talk", [COMPOUND_SENTENCE])
    ingest(config, embedder, llm=fact_llm())

    # Blank the provenance the way the pre-migration records carried it, and
    # mark the manifest as written by that older payload shape.
    client = open_client(config)
    try:
        store = fact_store(client, config)
        ids = list(store.known_ids())
        stale = []
        for fact_id, payload in store.fetch(ids).items():
            payload = dict(payload)
            payload["source_type"] = ""
            payload["locator"] = ""
            stale.append((fact_id, payload["text"], payload, embedder.embed_documents([payload["text"]])[0]))
        store.upsert(stale)
    finally:
        client.close()

    manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
    manifest["fact_payload_version"] = indexer_module.FACT_PAYLOAD_VERSION - 1
    config.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    llm = fact_llm()
    stats = ingest(config, embedder, llm=llm)
    assert llm.call_count == 0, "a payload rebuild must not call the model"
    assert stats.facts_refreshed == 3

    client = open_client(config)
    try:
        store = fact_store(client, config)
        payloads = list(store.fetch(list(store.known_ids())).values())
    finally:
        client.close()
    assert payloads, "the refresh must not lose the facts"
    assert all(p["source_type"] == "transcript" for p in payloads)
    assert all(p["locator"] for p in payloads), "every fact must carry a locator again"


def test_refreshing_payloads_does_not_extract_sources_that_have_none(config, embedder, workspace):
    """The trap: only a slice of the corpus has facts, and extraction costs a day.

    A payload refresh must heal what is already extracted and leave the rest
    alone. Asking for a refresh must never become an implicit request to extract
    the whole corpus.
    """
    from dmm.ingestion import indexer as indexer_module

    enable_facts(config)
    write_transcript(workspace / "transcripts", "v1", "Metformin talk", [COMPOUND_SENTENCE])
    ingest(config, embedder, llm=fact_llm())

    # A second transcript arrives, and facts are switched off for this run.
    write_transcript(workspace / "transcripts", "v2", "Second talk", [COMPOUND_SENTENCE])
    config.data["facts"]["enabled"] = False

    manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
    manifest["fact_payload_version"] = indexer_module.FACT_PAYLOAD_VERSION - 1
    config.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    llm = fact_llm()
    stats = ingest(config, embedder, llm=llm)
    assert llm.call_count == 0, "a refresh must not extract"
    assert stats.facts_refreshed == 3, "the already-extracted source must still be healed"

    manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
    assert not manifest["sources"]["v2"].get("facts_indexed"), (
        "the unextracted source must stay unextracted"
    )


def test_a_current_fact_payload_is_not_rewritten(config, embedder, workspace):
    enable_facts(config)
    write_transcript(workspace / "transcripts", "v1", "Metformin talk", [COMPOUND_SENTENCE])
    ingest(config, embedder, llm=fact_llm())
    stats = ingest(config, embedder, llm=fact_llm())
    assert stats.facts_refreshed == 0, "an unchanged payload shape must not re-upsert every fact"


def test_fact_ids_are_stable_for_the_same_statement():
    first = fact_identifier("chunk123", "Metformin may affect IGF-1.")
    second = fact_identifier("chunk123", "  metformin may affect igf-1.  ")
    assert first == second
    assert fact_identifier("chunk999", "Metformin may affect IGF-1.") != first


def test_extraction_drops_fragments_and_duplicates(config, embedder, workspace):
    enable_facts(config)
    noisy = {
        "facts": [
            {"fact": "Metformin lowers fasting glucose."},
            {"fact": "metformin lowers fasting glucose."},
            {"fact": "Yes."},
            {"fact": "Metformin is taken with food.", "category": "not_a_real_category"},
        ]
    }
    write_transcript(workspace / "transcripts", "v1", "Talk", ["Some content here about metformin. " * 3])
    stats = ingest(config, embedder, llm=fact_llm(noisy))
    assert stats.facts_total == 2

    cache_file = next((config.facts_dir).glob("*.json"))
    stored = json.loads(cache_file.read_text(encoding="utf-8"))
    facts = next(iter(stored["chunks"].values()))
    assert {fact["category"] for fact in facts} <= {"other"}


def test_an_extraction_failure_does_not_abort_ingestion(config, embedder, workspace):
    enable_facts(config)
    write_transcript(workspace / "transcripts", "v1", "Talk", ["Content about metformin here. " * 3])
    stats = ingest(config, embedder, llm=ScriptedLLM([]))
    assert stats.facts_total == 0
    assert stats.chunks_total > 0, "chunks must still be indexed when fact extraction yields nothing"


# -- the manifest reports; the cache and the store are the record -------------
def test_a_discarded_manifest_does_not_lose_the_extracted_corpus(config, embedder, workspace):
    """What actually happened: `MANIFEST_VERSION` was bumped, so `load_manifest`
    threw the file away and every source came back as never-extracted. 53,968
    facts were sitting in the cache the whole time. Recovering them must cost no
    model calls, and must not wait to be asked with `--facts`.
    """
    enable_facts(config)
    write_transcript(workspace / "transcripts", "v1", "Metformin talk", [COMPOUND_SENTENCE])
    ingest(config, embedder, llm=fact_llm())

    config.manifest_path.unlink()

    llm = fact_llm()
    stats = ingest(config, embedder, llm=llm, extract_facts=False)
    assert llm.call_count == 0, "a lost manifest must not re-extract a cached corpus"
    assert stats.facts_total == 3, "the cached facts must be found and counted"

    manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
    assert manifest["sources"]["v1"]["facts_indexed"], "the manifest must catch up with the cache"
    assert manifest["sources"]["v1"]["fact_count"] == 3


def test_the_lexical_fact_index_is_repaired_from_the_cache(config, embedder, workspace):
    """The consequence that made this worth finding.

    Both halves of hybrid retrieval score every query and their results are
    fused as though they had searched the same corpus. When a run concluded
    there were no facts it stopped rebuilding the lexical index, which sat at
    1,502 of 53,566 facts while vector search saw all of them. Nothing failed;
    the term-matching channel simply answered from 3% of the corpus.
    """
    enable_facts(config)
    write_transcript(workspace / "transcripts", "v1", "Metformin talk", [COMPOUND_SENTENCE])
    ingest(config, embedder, llm=fact_llm())

    # Leave the index where a run that believed the corpus had no facts left it.
    BM25Index.build([]).save(config.bm25_dir / FACT_BM25_FILE)
    assert len(load_indexes(config)[1]) == 0

    llm = fact_llm()
    ingest(config, embedder, llm=llm, extract_facts=False)
    assert llm.call_count == 0

    _, fact_index = load_indexes(config)
    assert len(fact_index) == 3, "term matching must search every fact vector search can"
    assert fact_index.search("IGF-1", top_k=5), "and must be able to find them"


def test_facts_the_store_lost_are_reindexed_from_the_cache(config, embedder, workspace):
    """Extraction flushes the cache before it embeds, on purpose: a kill during
    the expensive half must not discard model calls already paid for. The price
    is that the store can hold fewer facts than the cache does, and one real
    source was left 402 of its 475 facts short exactly that way.
    """
    enable_facts(config)
    write_transcript(workspace / "transcripts", "v1", "Metformin talk", [COMPOUND_SENTENCE])
    ingest(config, embedder, llm=fact_llm())

    client = open_client(config)
    try:
        store = fact_store(client, config)
        store.delete_ids(sorted(store.known_ids())[:2])
        assert len(store.known_ids()) == 1, "the store is now behind the cache"
    finally:
        client.close()

    llm = fact_llm()
    stats = ingest(config, embedder, llm=llm, extract_facts=False)
    assert llm.call_count == 0, "repairing the store must not call the model"
    assert stats.facts_recovered == 2

    client = open_client(config)
    try:
        assert len(fact_store(client, config).known_ids()) == 3
    finally:
        client.close()


def test_an_interrupted_extraction_keeps_the_sources_it_finished(config, embedder, workspace, monkeypatch):
    """Extraction runs for hours and the manifest used to be written only after
    the last source, so a kill threw away the record of the whole run.
    """
    from dmm.ingestion import indexer as indexer_module

    monkeypatch.setattr(indexer_module, "CHECKPOINT_EVERY_SOURCES", 2)
    enable_facts(config)
    for index in range(5):
        write_transcript(
            workspace / "transcripts", f"v{index}", f"Talk {index}", [COMPOUND_SENTENCE]
        )

    class DyingLLM(ScriptedLLM):
        """Stands in for the run being killed partway through."""

        def structured(self, model, prompt, schema, *, default=None, **kwargs):
            if self.call_count >= 4:
                raise KeyboardInterrupt("killed")
            return super().structured(model, prompt, schema, default=default, **kwargs)

    with pytest.raises(KeyboardInterrupt):
        ingest(config, embedder, llm=DyingLLM([("Extract every medically", ATOMIC_FACTS)]))

    manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
    finished = [name for name, record in manifest["sources"].items() if record.get("facts_indexed")]
    assert len(finished) == 4, (
        f"a killed run must keep the sources it finished; kept {sorted(finished)}"
    )

    # And the run that follows picks up where it stopped rather than restarting.
    llm = ScriptedLLM([("Extract every medically", ATOMIC_FACTS)])
    stats = ingest(config, embedder, llm=llm)
    assert llm.call_count == 1, "only the source that was interrupted may be extracted again"
    assert stats.facts_total == 15

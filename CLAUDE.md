# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**Read `agents.md` before changing anything.** It is the operating manual — ~950 lines of
hard rules, each one attached to the failure that produced it. This file orients; `agents.md`
governs. Where they appear to disagree, `agents.md` wins.

## What this is

Local, source-traceable drafting tools for PED harm-reduction documents. Two separate programs:

- **`pipeline.py`** — downloads YouTube audio, transcribes with faster-whisper, summarizes with
  Ollama, writes finalized JSON + text into `transcripts/`. It owns downloading and transcription;
  do not modify it as part of drafting work.
- **`rag_pipeline.py` + the `dmm/` package** — indexes that transcript corpus alongside the
  r/steroids wiki dump and a cleaned compound catalog, treats the result as the *authoritative
  factual source*, and generates a nine-section report per compound with per-section retrieval.

Everything runs on this machine: generation and embeddings via a local Ollama server, vectors in
embedded Qdrant under `storage/`, lexical search in a local BM25 index. No hosted API key anywhere.
Generated Markdown is **draft copy for clinical review via pull request**, never a conclusion.

## Environment and commands

Python 3.11, no virtualenv, PowerShell on Windows.

```powershell
python -m pip install -r requirements-rag.txt
ollama pull nomic-embed-text
ollama pull qwen3.5:9b
```

Tests run **without Ollama** (models are deterministic stand-ins; Qdrant runs for real, embedded,
in a temp dir):

```powershell
python -m pytest tests/ -q                    # full suite
python -m pytest tests/test_claims.py -q      # one file
python -m pytest tests/ -q -k grounding       # one case
```

After edits, per `agents.md`: run the suite, run relevant CLI help or a `search` check, and
`git diff --check`.

### `rag_pipeline.py` subcommands

| command | what it does |
|---|---|
| `catalog` | Build `catalog/*.json` from `raw_data.txt`, stripping commerce fields |
| `ingest` | Chunk, embed, and index every configured source. Idempotent. `--facts` opts into atomic fact extraction |
| `report <drug>` | Generate one report, section by section, plus structured frontmatter. `--sections`, `--alias`, `--no-debug` |
| `bulk` | Generate across the whole catalog. Triage-then-generate, resumable via a JSONL ledger. `--probe-only`, `--fresh`, `--force`, `--slug`, `--category`, `--limit`, `--min-evidence` |
| `search <query>` | Run hybrid retrieval directly and print hits with scores, locators, and which channels fired |
| `status` | Corpus and index state; warns when derived indexes have drifted from the vector store |
| `graph` | Rebuild the evidence graph from fact payloads already in Qdrant. No model calls |
| `hype` | Generate hypothetical questions over facts. Opt-in, resumable, costed before it starts |
| `replay <drug> <section>` | Re-organize and re-write one section over its **saved** evidence set (`debug/<slug>/<section>/final_evidence.json`) — no retrieval, no embedding. The harness for comparing organizer or writer prompts without also measuring corpus and planner drift |

## Architecture

Data flow, ingestion through report:

```
transcripts/ ┐
wiki dump    ┼─► loaders → SourceDocument → ASR correction → chunker → embeddings ─► Qdrant
             │                              (transcripts only)
catalog/     ┘                                  └─► fact_extractor (opt-in) ──────► + BM25
                                                                                    + graph / HyPE
                                                                                      (both OFF)

per section: planner → hybrid retrieve → coverage check → rerank → organizer → writer → claim_check
                                                                       └─ grounding on promoted details
separately:  metadata_extractor → metadata_grounding → frontmatter
```

- **Ingestion is source-agnostic.** A new source means a new loader producing `SourceDocument`s
  (`dmm/ingestion/source.py`); it does not mean touching the chunker, indexer, or retriever.
- **Retrieval is tuned for recall** (`dmm/retrieval/`): many queries per section, dense + lexical +
  entity channels fused *within* a query, then a budget allocated across queries. Prefer retrieving
  more and letting the organizer discard over narrowing the search.
- **The five generation stages stay separate** — planning, coverage, reranking, organizing, writing
  are distinct calls with distinct prompts. Do not merge them.
- **Two output files per report**: `drafts/rag/<slug>.md` (names no video and no speaker) and
  `drafts/rag/source-dossiers/<slug>.json` (every query, every evidence item with source ID, chunk
  ID, source type, URL, locator, source SHA-256, and the draft's own SHA-256). The dossier's
  `draft_sha256` must match the rendered Markdown.
- **Section headings are fixed; subsections are not.** Nine headings live in
  `config/report_sections.yaml` (overview, mechanism, ped_relevance, pharmacokinetics,
  adverse_effects, interactions, monitoring, long_term, takeaways). The organizer derives
  subsection structure per compound from the evidence actually retrieved — never hard-code it.
- **Tunables live in `config/`, not in code** — except the vocabularies that are a *consumer
  contract* (the eight dose contexts, the PK parameter names), which are constants in
  `dmm/generation/metadata.py` on purpose, so a YAML edit cannot introduce a value no frontend has
  seen. `FORMAT.md` is the parsing contract for both output files, and `tests/test_format_doc.py`
  compares its vocabulary lists against the constants and config they describe.

## Repo layout

- **Tracked and reviewable**: `rag_pipeline.py`, `dmm/`, `tests/`, `config/`, `catalog/`, and the
  five docs (`docs/ENGINEERING.md`, `agents.md`, `TODO.md`, `FORMAT.md`, `PED.md`) plus the
  public-facing `README.md`.
- **Untracked but load-bearing** — captured source data, the transcription program, and output:
  `pipeline.py`, `transcripts/`, `reddit_wiki_dump/`, `raw_data.txt`, `drafts/rag/`, `work/` (ad hoc
  measurement scripts and run logs). Overwriting anything here is **not recoverable from git**.
- **Generated and git-ignored**: `storage/` (Qdrant, BM25, embedding cache, fact cache, manifest),
  `debug/`, `drafts/catalog-context/`, the bulk ledger and probe.

Because of that split, **stage commits explicitly — never `git add -A`**, and check whether an
output path already holds a file before writing to it.

## Landmines

Each of these has already cost something:

- **`--set` is a global flag and must precede the subcommand.**
  `rag_pipeline.py --set KEY=VAL ingest --facts`, not the other way round.
- **Never scope a source type off with `--set` on a populated corpus.** `ingest` purges any source
  its own loaders did not produce, so `--set corpus.index_transcripts=false` once deleted all 330
  transcript sources from the live index — chunks, facts, BM25, manifest. The raw files and the
  on-disk fact cache survived; the derived copies did not.
- **`chunk_identifier()` hashes a frozen preimage.** Reorder or reformat it and every chunk ID
  changes, re-embedding the whole corpus.
- **An ordinary `ingest` is ~12 seconds; `--facts` is on the order of a day of GPU.** If an ingest
  runs for hours, fact extraction got switched on. "Add these transcripts" must never be able to
  start that on its own.
- **Fix Whisper misspellings in `dmm/ingestion/asr_corrections.py`, never in the transcript files.**
  Loaders are read-only; correction happens after loading and before chunking, and `sha256` is
  computed before it so change detection is unaffected.
- **Embedded Qdrant holds an exclusive directory lock.** `status`, `search`, and a second `report`
  are all blocked while `bulk` runs; the ledger is the observability. Switch
  `storage.qdrant.mode: server` before a long run.
- **`retrieval.fusion_mode: sum` exists only to reproduce old reports and must not become the
  default again.** Summing fusion scores across queries ranks by how generally a passage is about
  the compound, so the specific answer to a specific question never survives.
- **Judge a retrieval change on breadth, not on length or on how it reads.** `distinct_documents`,
  `max_items_from_one_source`, and `evidence_reaching_a_writer` in the stats block are what move;
  word count does not discriminate quality.
- **`corpus_fingerprint` covers the manifest's `settings` and `fact_settings`, every source hash,
  the four `generation.*_model` names, the whole `retrieval` block, and `storage.dense_backend`.**
  Nothing else — so a metadata or schema change does not invalidate an existing report, and
  regenerating for one means `bulk --force`. `storage.dense_backend` is in and the rest of
  `storage` is out on purpose: where the vectors live does not change a report, but how a tied
  document is ranked does, and RRF turns a tie into a real difference.
- **Reports go to `drafts/rag/`, never to `drafts/` directly** — that holds hand-authored drafts and
  the two routes must not be able to collide.
- **The evidence graph and HyPE both ship, both default off, and both were measured off.** Neither
  cleared its retention bar; HyPE's failure is representational (it can only add fact candidates, so
  in a fixed window it evicts chunks) and more generation cannot change the sign. Do not re-enable
  either without re-running the retention harness.
- **`PED.md` is audience context, never evidence.** It is passed in full to the planner, coverage
  checker, organizer, and writer, and is never chunked, embedded, or indexed.
  `tests/test_pipeline.py` enforces that.
- **Known open gap (as of 2026-09-04):** the fact cache is chunk-keyed but the ingest rebuild check
  is all-or-nothing per *source*, so a source with one corrected chunk loses all of its indexed
  facts. 75 previously fact-extracted transcripts are in that state. Nothing is lost — the cache
  still holds them — but closing it needs a chunk-level rebuild, and reaching for `--facts` risks
  the expensive path. See `agents.md`.

## Where to look

- **`agents.md`** — the rules. Read before changing code.
- **`docs/ENGINEERING.md`** — how each command works and why it is built that way. Its **Current
  limitations** section is the measured list of known defects; read it before concluding something
  is broken, and treat any figure in this file as stale next to it. This was the README and was
  moved here when the README became a public overview; no numbers in it changed.
- **`TODO.md`** — an ordered execution plan, not a bug list. Its head states what is done and what
  is open.
- **`FORMAT.md`** — the frontmatter and dossier contract, written to be sufficient on its own for a
  consumer outside this repo.
- **`PED.md`** — PED-user goals; audience context only.

## Evidence rules that apply to generated prose

Prose may explain a mechanism the corpus describes, but must not invent studies, numerical results,
guidelines, doses, or citations, and must not fill a gap from general knowledge of the drug class.
Preserve the source's hedging and attribution — "some people report" does not become "users
experience". Descriptive material must not become individualised instruction. Provenance (source
IDs, chunk IDs, locators, hashes) is preserved through every stage.

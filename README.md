# Drug Master Mind

Local, source-traceable drafting tools for PED harm-reduction documents.

There are two drafting routes in this repository. The **local RAG route**
(`rag_pipeline.py`, the `dmm/` package) is the current one: it treats the
finalized transcript corpus as the authoritative factual source and retrieves
from it separately for every report section. The **earlier route** (`v2.py`,
`retrieve_context.py`, `generate_drug_drafts.py` and the evidence-survey tools)
is retained and still runs; it pulls external literature from DailyMed and
PubMed and is documented further down.

Both produce Markdown drafts for review through the normal pull-request
process. A merged document is the reviewed invariant.

## Local RAG route

Everything runs on this machine. Generation and embedding go through a local
Ollama server, the vector store is an embedded Qdrant database under
`storage/`, and lexical search is a local BM25 index. No hosted API key is
required at any point.

```text
                         PED.md
                           │
                    domain/audience context
                           │
                           ▼
                    RETRIEVAL PLANNER
                           │
                section-specific queries
                           │
                           ▼
TRANSCRIPTS ──► CHUNK/INDEX ──► HYBRID RAG
                                 │
                       Qdrant + local embeddings
                                 │
                                 ▼
                         retrieved evidence
                                 │
                                 ▼
                         COVERAGE CHECK
                                 │
                     additional queries if needed
                                 │
                                 ▼
                         CONTENT ORGANIZER
                                 │
                                 ▼
                          SECTION WRITER
                                 │
                                 ▼
                            drug.md
```

### Setup

```powershell
python -m pip install -r requirements-rag.txt
ollama pull nomic-embed-text
ollama pull qwen3.5:9b
```

Model names are configuration, not code. Change them in `config/pipeline.yaml`
or per run with `--set generation.writer_model=gemma2:9b`.

### Index the corpus

```powershell
python rag_pipeline.py ingest transcripts/
```

Ingestion is idempotent. Chunk and fact identifiers are content hashes and
Qdrant point IDs are derived from them, so re-running upserts rather than
duplicates. A manifest under `storage/` records each transcript's SHA-256 along
with the chunking and embedding settings used, so an unchanged transcript is
skipped entirely, an edited one is reindexed and its stale chunks removed, and a
changed `chunk_size` or embedding model invalidates everything. Adding one
transcript costs one transcript.

Atomic fact extraction is a second, much slower pass — it calls a local model
once per chunk. It is cached per chunk and resumable, so run it incrementally:

```powershell
python rag_pipeline.py ingest --facts --limit 25
```

Budget for it. On an RTX 4070 with `qwen3.5:4b`, extraction runs about 6 seconds
per chunk and yields roughly 11 facts per chunk, so the current 12,453-chunk
corpus is on the order of a day of wall time. Interrupting is safe: chunk-keyed
caching means a rerun resumes where it stopped. A smaller model, or raising
`OLLAMA_NUM_PARALLEL` and issuing concurrent requests, trades quality or memory
for speed.

Reports work with or without facts. When facts exist they are retrieved
alongside chunks and each one carries the chunk ID, timestamps, and original
spoken text it came from.

### Generate a report

```powershell
python rag_pipeline.py report metformin --alias dimethylbiguanide
```

Each section runs its own full retrieval cycle: plan queries, search, merge and
deduplicate, check coverage, search again, organize, write. Aliases are read
from `drafts/catalog-context/<slug>.json` when that file exists, so a compound
already processed by the batch tool needs no `--alias` flags.

Useful flags: `--sections mechanism,adverse_effects` to regenerate part of a
report, `--no-debug` to skip intermediate artifacts, `--set` to override any
configuration value. Configured model names are checked against what Ollama has
installed before the run starts, so a typo surfaces immediately rather than
partway through the first section.

Two files are written:

- `drafts/rag/<slug>.md` — the draft. It names no video and no speaker.
- `drafts/rag/source-dossiers/<slug>.json` — every query executed, the coverage
  gaps found, the outline, and each evidence item with its video ID, URL,
  timestamp range, transcript path, and transcript SHA-256, plus the draft's own
  SHA-256.

These live under `drafts/rag/` rather than `drafts/` so this route can never
overwrite a draft produced by the earlier one, and so the two can be compared
side by side in review.

### Inspect

```powershell
python rag_pipeline.py status
python rag_pipeline.py search "metformin IGF-1" --alias metformin
```

`search` runs the hybrid retriever directly and prints each hit with its score,
source video, timestamp, and which channels fired. It is the fastest way to
check whether a fact is retrievable before asking why a report omitted it.

### Why it is built this way

The failure this design targets is silent omission. A report section may depend
on a passage that no single query phrasing will surface — a throwaway remark
about IGF-1 in the middle of a video about something else. So:

- **Many queries per section, not one.** A planner reads `PED.md` and the
  section objective and produces both general pharmacological queries and
  PED-context queries, plus deterministic seed queries from
  `config/report_sections.yaml` that run regardless of what the planner returns.
- **Hybrid retrieval, not vector-only.** Dense search handles paraphrase; BM25
  handles exact identifiers. The tokenizer keeps `IGF-1` intact and also emits
  `igf`, `1`, and `igf1`, so a query written any of those ways matches text
  written any other. Embedding models are routinely blind to that distinction.
- **Union and fuse, not truncate.** Results across all queries and channels are
  combined with reciprocal rank fusion, so a passage found by five queries
  outranks one found by a single query at rank 1.
- **A coverage pass.** A second model looks at what came back and names what is
  missing, returning more queries rather than answers. Iterations are capped by
  `retrieval.max_coverage_iterations`.
- **Five separate jobs, five separate calls.** Planning, coverage, reranking,
  organizing, and writing are distinct model calls with distinct prompts. No
  single call does more than one of them.
- **Later sections are pushed off the beaten path.** Corpora like this one
  contain a few long, thorough videos whose passages outrank everything for any
  query about the compound. Left alone they fill all nine sections and the
  report becomes nine variations on the same material. Evidence a previous
  section actually used is down-weighted — not excluded — by
  `retrieval.reused_evidence_penalty`, and the organizer is told which
  subsections earlier sections already wrote.

### PED.md is context, not evidence

`PED.md` is passed to the planner, coverage checker, organizer, and writer as
audience context. It is never chunked, never embedded, and never indexed. It
tells the planner that readers care about IGF-1, which is a reason to *search*
`metformin IGF-1`; it is never a reason to write that metformin affects IGF-1.
Every drug-specific factual claim must come from the transcript corpus. Tests
enforce both halves of this.

### Debug artifacts

With `debug.save_intermediate_results` enabled, each section writes:

```text
debug/metformin/mechanism/
  retrieval_plan.json      queries the planner produced
  retrieval_results.json   what each query returned, per channel
  coverage_pass_1.json     gaps identified and follow-up queries
  additional_results_1.json
  final_evidence.json      the fused, ranked evidence set with full provenance
  outline.json             subsections and evidence assignment
  section.md               the written section
```

When a report omits something it should have contained, these answer which
stage lost it: the planner never searched, retrieval never found, coverage never
noticed, the organizer discarded, or the writer omitted.

### Configuration

`config/pipeline.yaml` holds chunk sizes, retrieval limits, model choices per
role, and debug settings. `config/report_sections.yaml` holds the fixed
top-level section headings and their objectives. Subsection structure is not
configured — the organizer derives it per compound from the evidence retrieved,
so two compounds with different corpus coverage get different internal
structure.

### Tests

```powershell
python -m pytest tests/ -q
```

The suite runs without Ollama; models are replaced by deterministic stand-ins
while Qdrant runs for real, embedded, in a temporary directory. It covers
ingestion idempotency, provenance survival, chunk overlap, multi-query
execution, union and deduplication, lexical and dense channels working
independently and together, coverage-triggered retrieval and its iteration cap,
writer input isolation, and PED.md's separation from the evidence corpus.

`tests/test_needle_recall.py` is the integration test that motivated the
redesign: it buries a metformin/IGF-1 remark in a passage that is not a
semantically obvious match for `metformin mechanism`, surrounds it with eight
transcripts that discuss metformin's mechanism at length, and asserts that the
naive single-query dense pattern misses it while multi-query hybrid retrieval
finds it.

## Transcript ingestion

Both drafting routes consume the output of this program.

`pipeline.py` is the existing ingestion program. It downloads, transcribes, and
indexes YouTube videos into finalized files under `transcripts/`. Do not modify
it as part of the drafting pipeline.

For an NVIDIA GPU, run it with CUDA, float16 inference, an eight-item Whisper
batch, and English speech detection fixed in advance:

```powershell
python pipeline.py --device cuda --compute-type float16 --batch-size 8 `
  --language en "https://www.youtube.com/playlist?list=PLMsCFHHJY8L2a9-7X5eUWe93Zi0IzYo5x"
```

The pipeline enumerates the requested playlist, skips completed videos, and
resumes only unfinished videos from that playlist. It downloads audio into
`work/audio/`, transcribes it with faster-whisper, and saves recoverable raw
transcripts under `work/raw-transcripts/`. Ollama then summarizes each
timestamped transcript in chunks, checkpointing completed chunks under
`work/summary-cache/`. Successful videos produce matching JSON and plain-text
files in `transcripts/`; temporary audio, raw transcripts, and summary caches
are removed after completion. If the process is interrupted, rerun the same
command to continue from the saved audio, transcript, or summary chunks.

## Earlier drafting route

The tools below predate the local RAG route and are unchanged. They retrieve
external literature from DailyMed, PubMed, Europe PMC, and Semantic Scholar,
which the RAG route does not do. They work like this:

1. `v2.py` reads finalized transcript JSON and builds source-local retrieval
   artifacts.
2. `retrieve_context.py` gives `qwen3.5:9b` the full `PED.md` plus compact
   entity/topic keys. The model selects relevant IDs only.
3. The retrieval tool validates those IDs locally and hydrates the associated
   original transcript passages.
4. `generate_drug_drafts.py` writes each clinical-review section independently
   with `medgemma:4b`, then assembles the fixed Markdown structure. Each section
   receives its relevant source ideas and catalog fields; mechanism sections
   receive mechanism content, while adverse-effect sections receive
   `sideEffects` content.
5. The draft dossier records model, passages, sources, selection, and a hash of
   the written Markdown.

### Earlier route setup

Required local services and tools:

- Python 3.11+
- Ollama running at `http://localhost:11434`
- `qwen3.5:2b` installed in Ollama
- Internet access for DailyMed and PubMed retrieval

The legacy ingestion program has additional dependencies documented in its
imports, including `yt-dlp`, faster-whisper, Ollama's Python client, and
Pydantic.

### Generate A Draft

Build or refresh the retrieval corpus after new finalized transcripts arrive:

```powershell
python v2.py
```

Select metformin-related project context with the full PED goal document:

```powershell
python retrieve_context.py metformin --aliases dimethylbiguanide `
  --output drafts/retrieval/metformin.json --model qwen3.5:2b
```

Generate the draft:

```powershell
python generate_drug_drafts.py metformin --aliases dimethylbiguanide `
  --model qwen3.5:2b --context-window 65536 `
  --retrieval-context drafts/retrieval/metformin.json
```

### Batch Catalog Drafts

`raw_data.txt` contains three consecutive JSON arrays. The batch tool reads the
first compound array and third category array, ignores the middle stack array,
and excludes outlets, URLs, prices, price sizes, and image-credit links.

Preview the first compound job:

```powershell
python batch_generate_drafts.py --limit 1 --dry-run
```

Run one known compound by its source slug:

```powershell
python batch_generate_drafts.py --slug metformin
```

Generate drafts for every compound in `raw_data.txt`:

```powershell
python batch_generate_drafts.py --model qwen3.5:2b
```

By default, each batch job also extracts source-derived ideas from the sanitized
catalog fields and hydrated transcripts, researches each idea independently,
screens the evidence with `medgemma:4b`, and gives the resulting claim bank to
the section writer. Use `--skip-evidence` only for a faster legacy-style run.

The batch writer forwards `--section-output-tokens` to every independently
generated section. The default is `700`; raise it when a compound needs more
detail in individual sections:

```powershell
python batch_generate_drafts.py --slug metformin --section-output-tokens 900
```

The batch script processes all compounds sequentially, ignores the middle stack
array, and uses the third category array as catalog context. It automatically
passes each raw alias to retrieval and drafting, including aliases containing
commas, and preserves the raw `slug` for every output path. Each job writes a
vendor-neutral context record to `drafts/catalog-context/<slug>.json` alongside
its retrieval record, draft, and source dossier.

### Evidence Survey

Build a cached cross-source candidate survey before final drafting. The survey
uses fixed PED-domain coverage (including GH/IGF-1, muscle, exercise,
cardiometabolic, reproductive, hematology, and organ-marker domains), then
ranks and retains candidates within each domain rather than globally:

```powershell
python retrieve_evidence.py metformin --alias dimethylbiguanide
python screen_evidence.py drafts/evidence/metformin/candidates.json --model medgemma:4b
```

`screen_evidence.py` provides the full `PED.md` and canonical IDs from
`ped-guidance.json`. It retains only source-grounded claims relevant to PED
goals, and requires an exact effect, reported magnitude, comparator, time
frame, and source-supported mechanism when the supplied material reports them.

Hydrate full text only after abstract screening identifies a relevant study:

```powershell
python hydrate_open_access_fulltext.py drafts/evidence/metformin/candidates.json --limit 10
python screen_evidence.py drafts/evidence/metformin/candidates.json `
  --fulltext drafts/evidence/metformin/open-access-fulltext.json --model medgemma:4b
```

The full-text tool downloads only open-access PMC/Europe PMC XML and caches the
original response. It does not scrape publisher or paywalled sites.

Generated artifacts:

- `knowledge-index/catalog.v2.json`: compact entity and topic catalog.
- `knowledge-index/passages.v2.jsonl`: original transcript passages with
  source-local metadata.
- `drafts/retrieval/<drug>.json`: model-selected IDs and hydrated passages.
- `drafts/<drug>.md`: public-facing draft.
- `drafts/source-dossiers/<drug>.json`: provenance, sources, model, selection,
  and draft SHA-256.
- `drafts/evidence/<drug>/candidates.json`: cached-source normalized literature
  candidates.
- `drafts/evidence/<drug>/open-access-fulltext.json`: source-local PMC/Europe
  PMC open-access passages.
- `drafts/evidence/<drug>/claim-bank.json`: PED-filtered, source-grounded claims.
- `drafts/evidence/<drug>/source-ideas.json`: catalog/transcript-derived
  research questions with source-local provenance.
- `drafts/evidence/<drug>/candidates-by-idea.json`: external candidates and
  retrieval coverage for each source-derived idea.

## Context Rules

- `PED.md` is supplied in full to the selector and drafting model.
- `ped-guidance.json` maps a drug context to applicable PED goals and
  claim-specific external research questions.
- Transcript material supplies project context. It is not silently converted
  into external clinical evidence.
- Section writers may use established medical knowledge for pharmacology and
  clinical context, but must not invent studies, numerical results, guidelines,
  or citation IDs. Clinical reviewers verify generated medical content.
- The selector may return only catalog IDs. Hydration, limits, and provenance
  are local and deterministic.
- The draft dossier hash must match the rendered Markdown before review.

## Current Limitations

The current entity catalog begins with transcript mention labels and marks them
as unreviewed. Ambiguous or misspelled names require an alias-resolution layer
before they should be treated as canonical identities. Model output is draft
copy, not a clinical conclusion; reviewers must evaluate source applicability
and transcript-derived claims.

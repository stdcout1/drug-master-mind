# Drug Master Mind

Local, source-traceable drafting tools for PED harm-reduction documents.

`pipeline.py` downloads and transcribes source videos into `transcripts/`.
`rag_pipeline.py` and the `dmm/` package treat that corpus as the authoritative
factual source and generate reports from it, retrieving separately for every
report section.

Generated Markdown is a draft for review through the normal pull-request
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
                     drafts/rag/<drug>.md
```

### Setup

```powershell
python -m pip install -r requirements-rag.txt
ollama pull nomic-embed-text
ollama pull qwen3.5:9b
```

Model names are configuration, not code. Change them in `config/pipeline.yaml`
or per run with `--set generation.writer_model=gemma2:9b`.

### Build the compound catalog

```powershell
python rag_pipeline.py catalog
```

`raw_data.txt` is a CMS export of 434 compounds. Its `use`, `mechanism`,
`sideEffects`, and `dosage` fields are real pharmacology, but the same records
carry affiliate URLs, coupon codes, prices, and image attribution. This command
separates the two and writes the clean artifact everything else reads:

- `catalog/compounds.json` — 434 records, knowledge fields only (tracked, reviewable)
- `catalog/stacks.json` — 11 multi-compound protocol articles
- `catalog/categories.json`
- `catalog/build-report.json` — what was stripped, and from which record
- `drafts/catalog-context/<slug>.json` — per-compound alias lookup (generated, git-ignored)

Six fields are dropped wholesale: `outlets`, `price`, `priceSize`, `imageCredit`,
`imageCreditHref`, `structure`. Filtering is done **by field, not by keyword** —
a substring sweep would destroy real content, since "promo" is the stem of
"promotes", "order" appears in "an order of magnitude", and "Per vendor blend
concentrations (50mcg Clenbuterol + 5mg Yohimbine HCl per mL)" is a legitimate
dosing caveat on 29 blend products.

Two narrower scrubs handle contamination inside knowledge fields: five `notes`
carry a CMS sentence about structure-image sourcing, and one stack article opens
with a paragraph naming a coupon code. Both are removed at clause level so the
real content around them survives — `"A hydrolysate mixture rather than a single
defined molecule, so no single-structure image applies."` keeps the composition
fact and loses the image chatter. The build warns if the scrub matches an
unexpected number of records, because quietly gutting `notes` would otherwise be
invisible.

The build also reports **alias collisions**: six terms are claimed by two
compounds each, and `ala` is the dangerous one — alpha-linolenic acid (flax seed
oil) and alpha-lipoic acid are chemically unrelated. Collisions and very short
aliases are moved to `ambiguous_aliases`, which is recorded on the record but
kept out of the entity-matching channel so one compound's passages cannot be
pulled into another's report.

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
from `drafts/catalog-context/<slug>.json` when a record exists for the
compound, so those compounds need no `--alias` flags.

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

Regenerating a report overwrites both in place, so a draft you want to keep
should be moved or committed before the next run.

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

## Context rules

- The transcript corpus is the authoritative factual source. Every drug-specific
  claim in a generated report must originate there.
- `PED.md` is supplied in full to the planner, coverage checker, organizer, and
  writer as audience context. It is never indexed and never supports a factual
  claim about a substance.
- The writer may explain a mechanism the corpus describes, but must not invent
  studies, numerical results, guidelines, doses, or citations, and must not fill
  a gap from general knowledge of the drug class.
- Descriptive material must not become individualised instruction. Reporting
  that a dose range is discussed is in scope; telling a reader what to take is
  not.
- Hedging in the source survives into the draft. "Some people report" does not
  become "users experience".
- Source IDs, chunk IDs, timestamps, transcript hashes, and the draft hash are
  preserved through every stage. The dossier's `draft_sha256` must match the
  rendered Markdown before review.
- Generated Markdown is draft copy for clinical review, not a clinical
  conclusion.

## Current limitations

- Atomic fact extraction has been run over only a small slice of the corpus.
  Reports currently retrieve chunks alone, which works but forgoes the
  claim-level granularity facts provide.
- Entity linking leans on each transcript's `drugs_mentioned` summary field plus
  text matching. Those are unreviewed mention labels, so misspelled or ambiguous
  compound names still need aliases supplied by hand through `--alias` or a
  `drafts/catalog-context/<slug>.json` record.
- Transcription errors propagate. Whisper renders some spoken terms
  phonetically, and a passage saying "Trencoff" for "tren cough" is retrievable
  only through the surrounding text. The lexical channel mitigates this but does
  not fix it.
- There is no batch driver. `raw_data.txt` holds the full compound catalog but
  nothing reads it any more; generating reports for many compounds currently
  means invoking `rag_pipeline.py report` per compound.
- A report is only as complete as the corpus. When retrieval finds nothing on a
  topic the section says less rather than speculating, so thin coverage shows up
  as a short section, not a wrong one.

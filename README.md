# Drug Master Mind

Local, source-traceable drafting tools for PED harm-reduction documents.

`pipeline.py` downloads and transcribes source videos into `transcripts/`.
`rag_pipeline.py` and the `dmm/` package index that corpus alongside the
r/steroids wiki and the compound catalog, treat the result as the authoritative
factual source, and generate reports from it, retrieving separately for every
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
TRANSCRIPTS ┐
 WIKI PAGES ┼─► CHUNK/INDEX ──► HYBRID RAG
    CATALOG ┘                    │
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
python rag_pipeline.py ingest
```

Three sources are indexed into one collection, each retrievable and each
traceable back to its origin:

| source | what it is | chunks |
|---|---|---|
| `transcript` | 330 transcribed videos | 12,453 |
| `wiki` | 79 r/steroids wiki pages | 1,875 |
| `catalog` | 434 compound records | 442 |
| `catalog_stack` | 11 protocol articles | 34 |

The transcript corpus is deep on a few dozen compounds and silent on most of
the catalog — 220 of 434 compounds are never named in it. The wiki and the
catalog are what make those compounds answerable at all. Every chunk carries a
`source_type` and a human-readable locator (`01:23:45` for a transcript,
`trenbolone › Side Effects` for a wiki page, `mechanism` for a catalog field),
so a claim in a report can be traced to the sentence it came from regardless of
which source produced it. Individual sources can be turned off with
`ingestion.index_wiki` and `ingestion.index_catalog`.

Which wiki pages are indexed is policy, not code: `config/wiki_sources.yaml`
holds the include/exclude globs and is meant to be read and edited. It currently
keeps 79 pages and drops 31 — personal cycle logs, homebrew synthesis
instructions, two byte-identical duplicates, and navigation stubs. The wiki also
carries commerce (a lab-testing page with a discount code repeated seven times),
which is scrubbed at load rather than by dropping the page, since the same page
is 34 KB of useful bloodwork reference.

Ingestion is idempotent. Chunk and fact identifiers are content hashes and
Qdrant point IDs are derived from them, so re-running upserts rather than
duplicates. A manifest under `storage/` records each transcript's SHA-256 along
with the chunking and embedding settings used, so an unchanged transcript is
skipped entirely, an edited one is reindexed and its stale chunks removed, and a
changed `chunk_size` or embedding model invalidates everything. Adding one
transcript costs one transcript.

Atomic fact extraction is a second, much slower pass — it calls a local model
once per chunk — and it is **opt-in per run**:

```powershell
python rag_pipeline.py ingest --facts --limit 25
```

`--limit` caps how many sources a run does work on, skipping ones already
current, so repeating that command walks forward through the corpus 25 sources
at a time.

Budget for it. On an RTX 4070 with `qwen3.5:4b`, extraction runs about 6 seconds
per chunk and yields roughly 11 facts per chunk, so the current 14,804-chunk
corpus is on the order of a day of wall time. `--facts` prints that estimate
before it starts. Interrupting is safe: chunk-keyed caching means a rerun
resumes where it stopped. A smaller model trades quality for speed; note that
`extract_many` is a sequential loop, so raising `OLLAMA_NUM_PARALLEL` alone does
nothing without also issuing the requests concurrently.

Reports work with or without facts. When facts exist they are retrieved
alongside chunks and each one carries the chunk ID, timestamps, and original
spoken text it came from.

### Adding more transcripts

Transcribe them and re-ingest. There is no separate "add" command:

```powershell
python pipeline.py --device cuda --compute-type float16 --batch-size 8 `
  --language en "<video or playlist URL>"
python rag_pipeline.py ingest
```

`ingest` globs `transcripts/*.json`, hashes each file, and compares against the
manifest: a new file is indexed, an unchanged one is skipped, an edited one is
reindexed with its stale chunks removed first. Re-run it as often as you like.

**It is cheap, and it should stay cheap.** A no-op ingest over the current
854-source corpus takes about 12 seconds; only genuinely new chunks are
embedded, and everything already indexed is served from the embedding cache. If
an ingest ever runs for hours, something is wrong — almost certainly that fact
extraction got switched on. Walking and re-chunking the entire corpus accounts
for under five seconds of that; it is not worth optimising.

Two consequences worth knowing before a large addition:

- **New transcripts get chunks, not facts.** Extraction is a separate opt-in
  pass (above). Reports work either way.
- **Adding a transcript invalidates every existing report.** `bulk` decides what
  is current from a corpus fingerprint that includes the full source list, so
  one new transcript makes all of them stale and a rerun regenerates the lot.
  That is deliberate — new evidence should un-skip compounds that were below the
  floor and refresh reports that can now say more — but it means transcripts
  should go in *before* a long bulk run, not during or after.

If your transcripts do not come from `pipeline.py`, the loader needs one JSON
object per file with `id` (becomes the source ID; falls back to the filename)
and a non-empty `segments` list of `{id, start, end, text}`. Optionally `title`,
`webpage_url`, `channel`, `upload_date`, and a `summary` block carrying `topics`
and `drugs_mentioned`. A malformed file is reported and skipped rather than
killing the run — check `errors` in the printed summary.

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
  gaps found, the outline, and each evidence item with its source ID, chunk ID,
  source type, URL, and locator, plus the source file's SHA-256 and the draft's
  own SHA-256. Transcript evidence additionally carries its video ID, timestamp
  range, and transcript path.

Regenerating a report overwrites both in place, so a draft you want to keep
should be moved or committed before the next run.

### Generate reports in bulk

```powershell
python rag_pipeline.py bulk --probe-only    # triage first
python rag_pipeline.py bulk                 # then run it
```

`bulk` walks the catalog and generates a report for every compound the corpus
can actually support. It reuses one model, one embedder, and one Qdrant client
across the whole run.

**Triage runs first, and without an LLM.** For each compound it runs hybrid
retrieval on the compound's name and aliases and counts the evidence, with two
exclusions that matter: passages that do not name the compound are not counted,
because dense search returns its full top-k however irrelevant the neighbours
are; and the compound's own catalog entry is not counted, because every compound
trivially retrieves its own blurb. Without both, every compound in the catalog
clears any floor. Compounds below `bulk.evidence_floor` are skipped and recorded
with their count rather than producing an empty nine-section report. Passing
compounds are generated in descending coverage order, so the reports worth
having land first.

`--probe-only` writes `drafts/rag/bulk-probe.json` and generates nothing. That
is what tuning the floor against the real corpus looks like; the triage pass
over the full catalog takes about 33 minutes, the generation run takes tens of
hours.

On the current corpus the floor passes **138 of 411 candidate compounds**, about
21 hours of generation. It is calibrated, not guessed: `green-tea-extract` sits
at 11 items, and generating it produced a grounded report whose COMT mechanism
and hepatotoxicity warning both trace to real retrieved passages. Below 10 items
is untested. The sensitivity is shallow either way — `min_items: 8` passes 158
and `min_items: 15` passes 110 — so this is a dial, not a cliff.

The ranking it produces is a decent sanity check on the corpus: `boldenone` 78,
`halotestin` 78, `testosterone` 74, `tamoxifen` 72, `trenbolone` 66 at the top;
`clenbuterol` at 20, carried almost entirely by the wiki, which is what the wiki
was added for.

**The run is resumable**, which matters at that length. The ledger at
`drafts/rag/bulk-ledger.jsonl` is JSONL flushed after every compound, so a
killed run keeps everything it finished — a whole-file JSON rewrite is exactly
how a killed run loses its ledger. Resume is decided by a corpus fingerprint
plus the report's SHA-256 rather than by whether the file exists, so indexing
more sources correctly un-skips compounds that are now answerable, and a report
left half-written by a crash is regenerated instead of counting as done. (The
corollary: a report you edited by hand no longer matches its recorded hash and
will be rewritten. Move it out of `drafts/rag/` if you mean to keep it.) One
compound raising is isolated to that compound; five consecutive failures abort
the run, on the theory that Ollama died rather than that 400 compounds are
individually broken.

Flags: `--slug` (repeatable), `--category`, `--limit`, `--force`,
`--min-evidence` to override the floor for one run, `--probe-only`.

Two categories of catalog record are never targets. `Injection Supplies` is
twelve SKUs — sharps containers, alcohol pads, vial openers — which get indexed,
because "bacteriostatic water" is legitimately referenced elsewhere, but never
get a pharmacology report. Route variants (the eleven aerosol sprays) retrieve
their parent's evidence and would duplicate its report, so their text is indexed
under the parent instead.

Note that embedded Qdrant holds an exclusive directory lock, so `status`,
`search`, and a second `report` are all blocked while a bulk run is going. The
ledger is the observability. Switch `storage.qdrant.mode` to `server` before a
long run if that matters.

### Inspect

```powershell
python rag_pipeline.py status
python rag_pipeline.py search "metformin IGF-1" --alias metformin
```

`search` runs the hybrid retriever directly and prints each hit with its score,
its source and locator, and which channels fired. It is the fastest way to check
whether a fact is retrievable before asking why a report omitted it — and to see
which of the three sources is carrying a given compound.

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
  A third channel matches compound names and aliases directly, phrase-level:
  every word of a name must be present in a passage for it to count as naming
  that compound.
- **Union and fuse, not truncate.** Reciprocal rank fusion combines the channels
  *within* a query, which is the case RRF is designed for.
- **Budget allocated across the questions, not summed over them.** Combining the
  queries is a separate decision. Summing each document's fusion score over
  every query — the obvious choice, and the original one — measures how
  generally a passage is about the compound, not how well it answers anything:
  a passage at rank 10 for forty queries scores thirty times a passage at rank 1
  for one. A trenbolone report built that way filled 405 evidence slots from 203
  chunks of a 14,804-chunk corpus, took 78% of its evidence from four sources,
  and never surfaced the one page on the compound's respiratory effects even
  after its own coverage pass asked for exactly that. So most of the budget
  (`retrieval.span_reserve`) is now allocated by round-robin over the queries —
  each one contributes its best passage nobody has taken — and the remainder by
  summed score, which keeps the material several queries agree on. Queries are
  served in ascending order of their best candidate's summed score, so the slots
  go to the questions the score-ordered remainder would not have answered.
  `retrieval.max_items_per_source` stops one long source filling a section, and
  relaxes rather than under-fill when a compound has little coverage.
  `retrieval.fusion_mode: sum` restores the old behaviour for comparison.
- **A coverage pass.** A second model looks at what came back and names what is
  missing, returning more queries rather than answers. Iterations are capped by
  `retrieval.max_coverage_iterations`. Each pass keeps a candidate pool wider
  than the final set (`retrieval.candidate_pool_multiplier`) and the passes are
  merged and allocated together; merging only what each pass had already
  selected meant a follow-up query, with no accumulated score behind it, could
  never place anything.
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
- **The organizer structures, it does not gatekeep.** It returns subsections,
  an evidence assignment, and a list of items it considers off-topic. That last
  list is advice: the writer's evidence is topped back up to
  `generation.writer_evidence_limit` from what the organizer left out
  (`generation.writer_backfill`). Without it the organizer quietly halves the
  corpus — in one run it handed the pharmacokinetics section 10 of 45 items,
  having excluded the passage carrying the compound's active life, and then
  recorded in its own coverage note that no such figure was in the evidence.

### What the allocation change measured

Same corpus, same prompts, same nine sections, same 45 model calls and eleven
minutes of wall clock. Only the way retrieved passages are combined changed.

| | summed across queries | allocated across queries |
|---|---|---|
| distinct documents read | 203 | **288** |
| distinct sources | 26 | **68** |
| most items from one source, in one section | 24 of 45 | **8 of 45** |
| evidence items reaching a writer | 222 of 405 | **405 of 405** |
| passages the coverage rounds landed | 5 of 474 | **134 of 488** |

The two knobs were tuned by trying to break it rather than by taste. At
`span_reserve: 0.5` with `max_items_per_source: 12` the report reads deeper on a
few mechanisms — the one long video that covers them gets more room — and loses
every specific figure the change exists to recover, with distinct documents
falling back to 270. Depth on what four sources say is not worth the compound's
most-reported side effect going unmentioned, so the tighter setting ships.
Loosening them is a decision to partly re-enter the old failure.

There is a real cost, not just a gain: the trenbolone report is broader and
slightly shallower per mechanism than the one it replaced (7,867 words against
8,286; five mentions of aromatase against ten). That depth came from a single
video holding 24 of 45 slots in a section.

### PED.md is context, not evidence

`PED.md` is passed to the planner, coverage checker, organizer, and writer as
audience context. It is never chunked, never embedded, and never indexed. It
tells the planner that readers care about IGF-1, which is a reason to *search*
`metformin IGF-1`; it is never a reason to write that metformin affects IGF-1.
Every drug-specific factual claim must come from the indexed corpus. Tests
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
noticed, the organizer discarded, or the writer omitted. `retrieval_results.json`
carries a `query_rankings` map — the top documents each individual query ranked —
which is what makes "retrieval found it but selection dropped it" distinguishable
from "retrieval never found it".

The report stats block reports `distinct_documents`, `max_items_from_one_source`
and `evidence_reaching_a_writer` alongside the evidence count, because a report
can score 405 evidence items while reading 203 chunks and handing a writer 10 of
45 — and every one of those numbers looked healthy from the outside.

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

Each test names the failure it exists to prevent, and several of them exist
because the failure happened: catalog commerce fields surviving into the index,
a note scrub deleting the pharmacology around the artifact it was removing,
reddit's no-space `#Heading` dialect parsing as body text, a compound clearing
the evidence floor on its own catalog blurb, and multi-word names matching on
one word — which made every passage containing "time" evidence about Sleepy
Time.

`tests/test_needle_recall.py` holds the two integration tests that motivated
the redesign, one for each way a passage goes missing.

The first is hard to *find*: a metformin/IGF-1 remark buried in a passage that
is not a semantically obvious match for `metformin mechanism`, surrounded by
eight transcripts that discuss metformin's mechanism at length. The naive
single-query dense pattern misses it; multi-query hybrid retrieval finds it.

The second is easy to find and hard to *keep*: the best answer to one of the
section's questions, competing against a source that ranks for all of them. It
asserts both directions — that summing fusion scores across queries loses it,
and that allocating the budget across queries keeps it — so the fix is always
measured against the behaviour it replaced rather than against nothing.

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

- The indexed corpus — transcripts, wiki pages, and the clean catalog — is the
  authoritative factual source. Every drug-specific claim in a generated report
  must originate there. `raw_data.txt` is not a source; only the sanitised
  `catalog/` artifact is.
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
- Source IDs, chunk IDs, locators, source hashes, and the draft hash are
  preserved through every stage. The dossier's `draft_sha256` must match the
  rendered Markdown before review.
- Generated Markdown is draft copy for clinical review, not a clinical
  conclusion.

## Current limitations

- Atomic fact extraction has reached 22 of 330 transcripts, yielding 8,668
  facts, and no wiki page or catalog record at all. Those facts are retrieved
  alongside chunks and can carry a section — 83 of the 405 evidence items in the
  trenbolone report are facts — but claim-level granularity is available for an
  arbitrary slice of the corpus, namely whichever sources a partial extraction
  run happened to reach before it was stopped. The manifest does not record them
  as extracted, because it is written only when a run completes; redoing them is
  free from the chunk cache. `TODO.md` carries the cost of finishing it and the
  argument for doing the wiki first.
- Getting a fact in front of the writer does not guarantee the writer uses it.
  Across runs of identical configuration the wiki chunk carrying trenbolone's
  active life and A:A ratio reached eight of nine sections and was assigned by
  the organizer in five, and one run wrote those figures into the prose while
  the next wrote none of them. At `generation.writer_temperature: 0.4` the
  writing stage is the stochastic one. This is the only omission left that is
  genuinely the writer's; everything else previously blamed on it turned out to
  be retrieval or the organizer. Tracked in `TODO.md`.
- Entity linking leans on each transcript's `drugs_mentioned` summary field plus
  text matching. Those are unreviewed mention labels, so misspelled or ambiguous
  compound names still need aliases supplied by hand through `--alias` or a
  `drafts/catalog-context/<slug>.json` record.
- Transcription errors propagate. Whisper renders some spoken terms
  phonetically, and a passage saying "Trencoff" for "tren cough" is retrievable
  only through the surrounding text. The lexical channel mitigates this but does
  not fix it.
- Coverage is very uneven across the catalog. A few dozen compounds have hours
  of transcript discussion; most have a wiki page or a catalog paragraph and
  nothing else. The evidence floor turns that into a skip rather than a bad
  report, but it does not turn it into knowledge.
- Some wiki pages reached the dump with broken encoding, and stereochemistry
  markers are the casualty: `17?-methyl` for `17α-methyl`. This is not
  recoverable from the dump and is a known corpus defect.
- Catalog `notes` are first-person and opinionated in places, and they are
  indexed as evidence like anything else. Worth reviewing whether that field
  belongs in the corpus once there are enough reports to judge by.
- A report is only as complete as the corpus. When retrieval finds nothing on a
  topic the section says less rather than speculating, so thin coverage shows up
  as a short section, not a wrong one.

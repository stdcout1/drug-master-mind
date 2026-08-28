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
  an evidence assignment, and a disposition for everything it did not assign:
  `reserve`, `belongs_elsewhere`, or `irrelevant`. Those are advice. They set
  the order the writer's evidence is topped back up in and the label each item
  is rendered with, never whether it arrives: the writer still receives
  `generation.writer_evidence_limit` items
  (`generation.backfill_dispositions`, `generation.writer_backfill`). Without
  that the organizer quietly halves the corpus — in one run it handed the
  pharmacokinetics section 10 of 45 items, having excluded the passage carrying
  the compound's active life, and then recorded in its own coverage note that no
  such figure was in the evidence.
- **The organizer also names the facts that must survive.** Structure was not
  enough. A passage can be assigned to exactly the right subsection and still
  lose the figure it was assigned for, because a writer handed forty-five
  passages has nothing telling it which of the several hundred numbers in that
  block the section would be wrong without. So each subsection carries
  `key_details`: a short list of factual commitments, each pointing at evidence
  IDs and quoting spans copied from them. The writer receives those above the
  evidence block, as content it decides how to phrase rather than whether to
  keep. See [Grounded claims](#grounded-claims-and-hydration).
- **Selected evidence is hydrated before it is read.** Chunks are indexed small
  because small chunks rank well, and every chunk already stores up to
  `chunking.context_chars` of the source text on each side of it. That context
  reached the debug artifacts and no model. It is now rendered under its own
  labels, budgeted by `generation.hydration.*`, once an item has survived
  selection — no re-indexing, no second retrieval, no change to any chunk ID.

### Grounded claims and hydration

Retrieval stopped being the problem before this was written. In the trenbolone
pharmacokinetics run, the wiki monograph chunk carrying `Active life: 2-3 days`
ranked fourth of forty-five, and the passage carrying the
hexahydrobenzocarbonate half-life ranked thirteenth. Both reached the writer.
One figure reached the prose and the other did not, and the difference was
entirely what the organizer had done with them: it had typed "approx. 8 days"
into one subsection's `focus` sentence, and put the active-life chunk in its
exclusions. Survival was incidental.

Two changes make it deliberate.

**The plan carries facts, not just structure.** Each subsection may promote
`key_details` — a factual commitment, the evidence it comes from, and spans
copied verbatim from that evidence:

```json
{
  "detail": "The active life of trenbolone is reported as 2-3 days.",
  "evidence_ids": ["E4"],
  "supporting_spans": [{"text": "Active life: 2-3 days", "evidence_id": "E4", "origin": "text"}]
}
```

Every one is checked before the writer sees it, deterministically and with no
model call (`dmm/generation/grounding.py`). The span has to appear in the
evidence it cites, after normalisation that forgives markdown emphasis, smart
punctuation and a Whisper phonetic wobble. Every number in the detail has to
appear in that evidence, with word-numbers and digits treated alike — a
transcript saying "eight days" grounds a plan written as "approximately 8 days".
And `generation.claims.min_term_overlap` of the detail's wording has to come
from the evidence too, compared after light stemming so "aromatization" and
"aromatize" count as one word. That last check is a backstop, not a paraphrase
detector, and it is calibrated rather than chosen: on one section an overreach
("repeated administration causes accumulation" promoted as "steady state is
reached over the course of a cycle" — the corpus contains neither "steady" nor
"state") scored 12%, while three real paraphrases scored 31%, 44% and 56%. Set
at 0.5 it discarded all three. A paraphrase uses different words; that is what
makes it a paraphrase, so what this can separate is "worded differently" from
"about something else". What is rejected is recorded in `outline.json` under
`rejected_details`, not swallowed. Spans are only ever matched against retrieved
`Evidence`, so `PED.md` cannot ground a claim — the guard is structural, not a
line in a prompt.

Only promoted details are mandatory. The other forty-four items stay
supporting material, which is what stops a report becoming a fact dump and
stops a header block's molecular weight following its active life into every
section that retrieved the same chunk.

**Selected evidence is hydrated.** `E13`'s retrieved sentence carries one
ester's half-life; the acetate and enanthate figures are in the source text
stored beside it, under the same chunk and source IDs, in a subsection about
half-lives across esters. Every chunk has carried that context since ingestion
and no model had ever seen it. Both the organizer and the writer now get it,
labelled separately from the passage so neither can be mistaken for the other:

```text
[E13] ASSIGNED
  NEARBY CONTEXT BEFORE: The half-life of Trimbalone acetate is between one to three days…
  RETRIEVED PASSAGE: …hexahydrobenzocarbonate half-life is eight days…
  NEARBY CONTEXT AFTER: …
```

The organizer is hydrated as well as the writer because it can only promote a
span it was shown. Budgets (`generation.hydration.*`) are spent in render order,
so assigned material keeps its context and a long tail gives it up rather than
the prompt running past `llm.context_window`.

**Then the prose is checked against the plan.** `claim_coverage.json` records
each promoted detail, its evidence, its spans, the numeric and term anchors
derived from it, and whether the section carries them. Numbers are matched as
written — `2-3 days` is one expression, so a section mentioning "2 mg" and
"3 weeks" in different paragraphs has not preserved it. Only when something is
missing does `generation.claim_repair` spend a model call, and it revises the
prose the writer already produced rather than regenerating the section, because
a re-roll changes every other decision that section made.

`generation.writer_temperature` is now `0`, with an optional
`generation.writer_seed`. That is reproducibility, not the fix — the point of
the plan-and-check path is that it holds when a generative writer fails to
notice something.

To measure any of this without retrieval variation being attributed to it:

```powershell
python rag_pipeline.py replay trenbolone pharmacokinetics
```

which re-runs organizing, writing, and the check over the saved
`final_evidence.json` — same forty-five items, same order, same provenance, no
embedding and no search.

Two things fell out of building it. The outline roughly doubled in size, so
`generation.organizer_num_predict` had to go from 2000 to 4000; and a response
truncated at that limit used to be *silently misread* rather than failing, since
scanning for the first decodable object in a cut-off outline returns its first
subsection — a dict with no `subsections` key, which every consumer downstream
reads as "the organizer produced nothing", and the section was then written as
one untitled block. `extract_json_object` now repairs a truncated outer object
in preference to returning a fragment from inside it, and `salvaged_json_responses`
in the stats block says when that happened.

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
  outline.json             subsections, evidence dispositions, grounded claims,
                           and the claims that failed grounding
  writer_evidence.json     what reached the writer: disposition and how much
                           surrounding context, per item
  writer_evidence.txt      the evidence block as the writer actually saw it
  claim_coverage.json      each promoted detail, and whether the prose kept it
  section.md               the written section
```

When a report omits something it should have contained, these answer which
stage lost it: the planner never searched, retrieval never found, coverage never
noticed, the organizer neither assigned nor promoted it, the organizer promoted
it and the claim failed grounding, or the writer omitted it despite the
commitment. `retrieval_results.json` carries a `query_rankings` map — the top
documents each individual query ranked — which is what makes "retrieval found it
but selection dropped it" distinguishable from "retrieval never found it".
`outline.json`, `writer_evidence.json` and `claim_coverage.json` do the same for
the three stages after it, so the chain reads end to end:

```text
retrieved?  ->  retrieval_results.json
selected?   ->  final_evidence.json
promoted?   ->  outline.json  (key_details / rejected_details)
seen how?   ->  writer_evidence.json, writer_evidence.txt
written?    ->  claim_coverage.json
```

The report stats block reports `distinct_documents`, `max_items_from_one_source`
and `evidence_reaching_a_writer` alongside the evidence count, because a report
can score 405 evidence items while reading 203 chunks and handing a writer 10 of
45 — and every one of those numbers looked healthy from the outside. It also
reports `planned_details` and `planned_details_missing`, which say how much the
plan committed to and how much of that the prose dropped, and
`salvaged_json_responses`, which is nonzero when a structured response was cut
off and read back from its complete prefix — a signal that a `num_predict` for
that role is too tight, not that anything failed.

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
writer input isolation, grounded claim validation, evidence hydration, and
PED.md's separation from the evidence corpus.

Each test names the failure it exists to prevent, and several of them exist
because the failure happened: catalog commerce fields surviving into the index,
a note scrub deleting the pharmacology around the artifact it was removing,
reddit's no-space `#Heading` dialect parsing as body text, a compound clearing
the evidence floor on its own catalog blurb, multi-word names matching on one
word — which made every passage containing "time" evidence about Sleepy Time —
and a truncated outline being read back as its own first subsection, which
turned a whole section into one untitled block.

`tests/test_claims.py` covers the grounded-detail path: that a promoted detail
binds to its evidence, that its spans are checked against that evidence, that an
ungrounded one is discarded and recorded, that promoting one number in a header
block does not make the rest of the block mandatory, that reserve and
belongs-elsewhere evidence still reaches the writer without becoming a
commitment, and that PED.md cannot ground a claim. It also pins the overlap
floor's calibration against the four cases it was measured on, so tightening it
back into a paraphrase detector fails loudly.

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
- Getting a fact in front of the writer used to not guarantee the writer used
  it. Grounded claims, hydration, and the post-write check address that; see
  [Grounded claims and hydration](#grounded-claims-and-hydration). On a full
  nine-section trenbolone report all 101 promoted details reached the prose, and
  all four of the figures that motivated the work landed in the section each
  belongs to. What remains is that the *organizer* is now the stochastic stage:
  it runs at `generation.organizer_temperature: 0.2` with no seed, so which
  facts get promoted varies between runs of identical configuration. Across five
  frozen-evidence replays of one section the active-life figure was promoted in
  three. That moves the variability from "did the writer notice" to "did the
  plan ask", which is visible in `outline.json` rather than only in the
  paragraph, and it is one seed away from being pinned.
- Reports are shorter: 6,544 words against 7,867 for the same compound, with
  retrieval breadth unmoved (296 distinct documents against 288, 8 items from
  one source, 405 of 405 reaching a writer). That is the writer spending fewer
  words per fact rather than the report reading less material, but 17% is a real
  change and worth watching across more compounds before it is called an
  improvement.
- The organizer files a large share of a section's evidence under
  `belongs_elsewhere` — up to 35 of 45 in some sections. It all still reaches the
  writer through backfill, so nothing is lost, but
  `generation.backfill_dispositions` is the knob if that judgement turns out to
  be worth acting on rather than only labelling.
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

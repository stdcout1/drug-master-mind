# Drug Master Mind

Local, source-traceable drafting tools for PED harm-reduction documents.

`pipeline.py` downloads and transcribes source videos into `transcripts/`.
`rag_pipeline.py` and the `dmm/` package index that corpus alongside the
r/steroids wiki and the compound catalog, treat the result as the authoritative
factual source, and generate reports from it, retrieving separately for every
report section.

Generated Markdown is a draft for review through the normal pull-request
process. A merged document is the reviewed invariant.

**State, 2026-09-08.** The corpus is generated: **192 reports and 192 dossiers**
in `drafts/rag/`, one `corpus_fingerprint` and `schema_version: 6` across all of
them, every `draft_sha256` matching its report. 192 of 411 candidate compounds
clear the evidence floor; the other 219 are below it and 23 are excluded by
category. Nothing above is still changing what a report contains, so the open
work is defects found by reading the finished corpus rather than features —
**Current limitations** below is the measured list, and `TODO.md` item 13 is the
largest of them.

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
| `transcript` | 330 transcribed videos | 12,455 |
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

The manifest is a report, not the record. What has been extracted is held by the
content-addressed fact cache and what has been indexed is held by Qdrant, so a
manifest that is lost or discarded costs bookkeeping and never model calls: the
next `ingest` rebuilds it from the cache. `python rag_pipeline.py status` prints
the size of the vector and lexical indexes side by side and warns when they
disagree, because a lexical index that has fallen behind produces no error —
term matching just answers from a smaller corpus than vector search does.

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
resumes where it stopped, the manifest is checkpointed every ten sources so a
kill does not discard the record of the run, and an ordinary `ingest` afterwards
repairs the manifest, the vector store, and the lexical index from the cache
without calling the model. A smaller model trades quality for speed; note that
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

The same command also produces the structured frontmatter — esters, reported
human dosing, routes, formulations, pharmacokinetic figures, monitoring markers.
That is a separate retrieval and three more model calls, not a second command;
see **Structured metadata** below.

Two files are written:

- `drafts/rag/<slug>.md` — the draft. It names no video and no speaker.
- `drafts/rag/source-dossiers/<slug>.json` — every query executed, the coverage
  gaps found, the outline, and each evidence item with its source ID, chunk ID,
  source type, URL, and locator, plus the source file's SHA-256 and the draft's
  own SHA-256. Transcript evidence additionally carries its video ID, timestamp
  range, and transcript path. `structured_metadata` holds the frontmatter's
  evidence, so every `evidence_refs` entry resolves to a real passage.

`FORMAT.md` is the parsing contract for both files: every key, every value each
key may take, which vocabularies are closed and which may grow, and what each
value does and does not assert. It is written to be enough on its own to build a
consumer against, since the consumer does not live in this repository, and
`tests/test_format_doc.py` compares its vocabulary lists against the constants
and configuration they describe so it cannot fall behind them.

Regenerating a report overwrites both in place, so a draft you want to keep
should be moved or committed before the next run.

### Generate reports in bulk

```powershell
python rag_pipeline.py bulk --probe-only    # triage first
python rag_pipeline.py bulk                 # then run it
python rag_pipeline.py bulk --fresh         # safely regenerate current reports
python rag_pipeline.py bulk --force         # regenerate, overwriting protected output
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

On the current corpus the floor passes **192 of 411 candidate compounds**. It is
calibrated, not guessed: `green-tea-extract` sits at 11 items, and generating it
produced a grounded report whose COMT mechanism and hepatotoxicity warning both
trace to real retrieved passages. Below 10 items is untested.

That was 138 before atomic fact extraction completed, and the 54 compounds that
newly clear it are peptides, SARMs and ordinary pharmaceuticals — `selank`,
`mots-c`, `pt-141-bremelanotide`, `gonadorelin`, `cardarine-gw501516`,
`propranolol` — the classes that were thin precisely because their material was
buried inside long chunks about something else.

**The sensitivity has changed shape with it.** `min_items: 8` now passes 195
against 10's 192, so lowering the floor buys almost nothing; `15` passes 171 and
`20` still passes 143, more than the whole catalog cleared in August. It is
still a dial rather than a cliff, but the useful end of the dial is now the top.

The ranking it produces is a decent sanity check on the corpus: `boldenone` 78,
`halotestin` 78, `testosterone` 74, `tamoxifen` 72, `trenbolone` 66 at the top;
`clenbuterol` at 20, carried almost entirely by the wiki, which is what the wiki
was added for.

**The run is resumable**, which matters at that length. The ledger at
`drafts/rag/bulk-ledger.jsonl` is JSONL flushed after every compound, so a
killed run keeps everything it finished — a whole-file JSON rewrite is exactly
how a killed run loses its ledger. Resume is decided by a corpus fingerprint
plus the SHA-256 hashes of both the Markdown report and its source dossier,
rather than by whether a file exists. Indexing more sources correctly un-skips
compounds that are now answerable, and an unchanged report generated against an
old fingerprint can be safely replaced. The last successful hashes remain
authoritative even if a later attempt failed or the compound subsequently fell
below the evidence floor.

Existing output is never treated as permission to overwrite it. If either file
was edited, only one member of the pair exists, or files exist without a
successful ledger entry, the compound is reported as a conflict and skipped
while the rest of the run continues. The command exits nonzero after finishing
if it encountered any conflicts. This matters because `drafts/rag/` is commonly
untracked and an overwrite may not be recoverable from Git.

`--fresh` regenerates every eligible report, including reports that are already
current, but only when both existing files still match their ledger hashes. It
does not delete outputs or truncate the append-only ledger, and it will not
clear a conflict.

`--force` is the escape hatch, and it genuinely overwrites: it skips the
conflict check and writes unguarded, so it can replace a hand-edited report or
adopt outputs written by the single-compound `report` command. Without it a
conflict has no way out, and a compound generated outside a bulk run can never
be picked up by one. It still appends to the ledger rather than truncating it,
but the file it replaces may not be recoverable from Git — reach for `--fresh`
first. One compound raising is isolated to that compound; five consecutive
failures abort the run, on the theory that Ollama died rather than that 400
compounds are individually broken.

**The ledger records what metadata each compound produced**, so a run of
hundreds is triageable for the frontmatter without opening a single report. Each
written entry carries `metadata_items`, `metadata_rejected`, a `metadata_fields`
breakdown and `metadata_error`, and the run's summary adds `metadata_items`,
`compounds_with_esters`, `compounds_with_dosing` and `metadata_failed`. The
breakdown is the useful part: "14 items" and "14 items, none of them esters" are
different outcomes and only one is worth investigating. A large
`metadata_rejected` beside a healthy count is grounding doing its job; both at
zero across many compounds is retrieval or vocabulary failing, which is a
different problem with a different fix.

A metadata failure is isolated one level below a compound failure: the report is
still written and still counted as written, and `metadata_failed` counts it
separately — otherwise two hundred drafts with empty frontmatter look like two
hundred good ones.

Flags: `--slug` (repeatable), `--category`, `--limit`, `--fresh`, `--force`
(overwrites protected output; the only way to clear a conflict),
`--min-evidence` to override the floor for one run, `--probe-only`.

A run reports both of its phases. Triage logs progress every 25 compounds with
a rate and an estimate; the `[plan]` line then states how many compounds it
will generate, skip as current, refuse as conflicts, and drop below the floor,
before any of it happens; and each generated compound logs its position and a
running ETA. A multi-day run should never be indistinguishable from a stuck
one.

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

`status` also reports the evidence graph and the question index beside the chunk
and fact counts, and warns when either has fallen behind the vector store. Both
are derived indexes, and a derived index that quietly searches a smaller corpus
than its partner is a failure mode this project has already paid for once.

```powershell
python rag_pipeline.py graph          # rebuild the evidence graph, no model calls
python rag_pipeline.py hype --limit 500   # generate questions for facts, opt-in
```

`graph` reads the fact payloads already in Qdrant and rebuilds the fact/entity/
domain index in seconds; `ingest` keeps it current on its own, so this is for
when `status` says it has drifted. `hype` is a model run and says what it will
cost before it starts.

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

`generation.writer_temperature` is now `0`, and all three generative stages have
a sampling seed beside it: `generation.writer_seed`,
`generation.organizer_seed` and `generation.metadata_seed`, each pinned to `7`
by default. They are reproducibility, not the fix —
the point of the plan-and-check path is that it holds when a generative writer
fails to notice something. What the organizer seed buys is that the *plan* can be
compared against itself: identical evidence and identical configuration name the
same details twice, so a change to the organizer is attributable rather than
being lost in the stage varying on its own. A seed makes a plan repeatable; it
does not make it right.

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

### When the writer transcribes instead of writing

Grounding asks whether a claim is supported by its evidence. A section that has
copied its evidence passes that perfectly, because it *is* the evidence — so the
one failure grounding cannot see is the writer reproducing its sources instead of
reporting from them.

It was found by reading a finished masteron report. The `interactions` section
had a healthy word count, four `###` headings, no error anywhere in the dossier
and prose like this:

> …you still need ancillaries and over-the-counter supplements to keep your
> total cholesterol levels in your lipid parameters. under control i don't use
> scientific evidence to um exclude the azetimibe…

That is a transcript, filler words and all, with a mis-transcribed drug name and
no sentence boundary. Four of its paragraphs also ended mid-word on `…` — the
character `prompts._clip` appends to an excerpt it had to cut — and ran straight
into the next heading.

The measurement is the fraction of twelve-word runs in the finished prose that
also appear in the evidence block. Twelve consecutive identical words is not a
shared term of art; it is a sentence being carried across. Over the 56 sections
with debug artifacts on disk:

| section | ratio | what it reads like |
|---|---|---|
| masteron/interactions | 0.81 | raw transcript |
| equipoise/interactions | 0.65 | raw transcript |
| clenbuterol/adverse-effects | 0.33 | mixed |
| growth-hormone/overview | 0.30 | mixed |
| trenbolone/mechanism | 0.27 | wiki prose, reads fine |
| median of all 56 | 0.01 | written |

Note the last two. Copying a wiki monograph produces a readable section, and
copying a transcript does not, so the ratio alone cannot be the whole test —
which is why a carried clip marker is judged separately. Nothing else in the
pipeline writes that character, so one of them is proof rather than suspicion.

`generation.transcription.max_verbatim_ratio` defaults to 0.30, above every
healthy section and below both failures, so an ordinary section never buys the
extra call. A section over the line is written once more with the failure named,
as role `transcription_repair`, and the second attempt is kept only if it
actually reads less like the source — a rewrite that copies just as much has said
the evidence is the problem, and the first answer at least had the writer's whole
attention. Set `repair: false` to keep measuring without paying.

Three numbers in the stats block say what happened: `transcribed_sections`,
`max_verbatim_ratio`, and `repeated_subsection_titles` — the last because 17 of
the 27 reports on disk reuse a `###` title, one of them six times, and the
organizer's "already covered" block had been listing whole sections rather than
the individual titles it was asking about.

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

### Structured metadata

The report's frontmatter is the contract a frontend and a backend parse. Until
schema 4 it carried a name, an alias list and three empty placeholders;
everything else a consumer wanted lived in the prose, so "does this compound
have an acetate ester" meant fuzzy-matching the body text and "what did each
separate source report as a dose" was unanswerable.

Schema 5 finishes the block. Every key in it now has an extractor behind it, and
the two that were never going to get one — `reported_concentrations` and
`source_disagreements` — are gone rather than emitted empty forever. A v4 report
still carries them, and `dmm/report_frontmatter.py` passes unrecognised keys
through, so nothing has to be regenerated before a consumer works.

```yaml
---
schema_version: 6
name: Trenbolone
generic_name: trenbolone
aliases: [Tren, Parabolan]
drug_classes: [anabolic_androgenic_steroid, nortestosterone_derivative]
cas_number: ''
atc_code: ''
routes: [intramuscular]
forms: [injectable_oil]
esters:
  - id: acetate
    name: Acetate
    aliases: []
    evidence_refs: [E4, E13]
reported_dosing:
  - context: performance_use_report
    reported_text: For men, the sustainable and tolerable dose is 50 to 75 milligrams weekly
    dose: {min: 50, max: 75, unit: mg}
    frequency: {count: 1, period: week}
    normalized:
      amount_per_week: {min: 50, max: 75, unit: mg/week, derived: true}
    ester: acetate
    routes: [intramuscular, subcutaneous]
    nuance: ["the deleterious dose is over 75 milligrams weekly"]
    evidence_refs: [E17]
pharmacokinetics:
  - {parameter: active_life, min: 2, max: 3, unit: day, evidence_refs: [E1]}
monitoring:
  - {marker: hematocrit, category: hematology, evidence_refs: [E91]}
risk_domains:
  - {domain: hematologic, concerns: [erythrocytosis], evidence_refs: [E31]}
  - {domain: cardiovascular, concerns: [blood_pressure_effects], evidence_refs: [E84]}
  - {domain: endocrine, concerns: [assay_interference], evidence_refs: [E44]}
---
```

**It is a sixth operation, with its own retrieval.** The section writer keeps
writing prose and is not involved. The reason it retrieves separately rather
than reading the finished Markdown is the ester case: a trenbolone report can be
entirely correct while mentioning only the acetate, because that is what the
passages its sections were handed happened to discuss. The corpus documents the
enanthate and the hexahydrobenzylcarbonate as well. Scraping the prose finds one
of three. Asking retrieval directly, with queries named after the thing being
looked for, finds all three. The same argument applies to dosing: five sources
reporting five different ranges is five entries here, where the prose reasonably
picked one range to discuss.

**`drug_classes` is answered here too, and it is the one field with a stricter
locality rule than the rest.** It was a declared placeholder that rendered `[]`
for every compound; it is now read by the identity pass, out of the same
passages, against a vocabulary in `config/metadata_objectives.yaml` — 50 class
ids drawn from what this corpus actually writes, which is why `anabolic steroid`
and `anabolic androgenic steroid` are two spellings of one id rather than two
ids (the corpus writes the short form 544 times and the long one 16). The
stricter rule is that the quoted span has to name the compound *and* the class
together. A route can be stated impersonally in a passage that is already about
the compound — "inject every other day" means the compound the passage is about
— but the sentence "Boldenone is an anabolic steroid, and most people run an
aromatase inhibitor with it" contains two classes, and only the first is
boldenone's. The second names no compound at all, so the fail-open rule that
serves routes well would have handed it over. A class is a definition, and a
definition names its subject.

`config/metadata_objectives.yaml` holds the four objectives — `identity`,
`dosing`, `pharmacology`, `lab_interference` (being retired; see below) — plus
one per risk domain (below),
as deterministic `{drug}` query templates, expanded
over the compound and its first few aliases the way `seed_queries` are. The
catalog already records "Trenbolone Acetate" and "Tren Hex" as aliases, so those
names are issued as queries in their own right. The expansion spends
`metadata.max_queries_per_objective` on the bare names first, then every
template for the compound itself, then the aliases: expanding the other way
round spent the whole budget on the first third of the template list, and a
compound with two aliases was never asked about its routes, its concentration or
its class at all. Each objective calls the
existing hybrid retriever with its own query list and its own `limit` and
overrides none of the tuning: `span_reserve`, `max_items_per_source`,
`fusion_mode`, the channel weights and hydration all come off the retriever
exactly as a section's retrieval leaves them. Recall here comes from asking more
questions, not from loosening anything, which is what makes it structurally
unable to change what a section retrieves.

**A risk-domain pass reads a narrower window than the other four, and the
number was measured rather than chosen.** Sixteen domain prompts rendering 45
evidence items and 12 KB of hydration each were the largest single block of
prefill in a report, and each of them grounded between zero and five items out
of the 45 it was shown. But smaller is not automatically better: the passage a
domain would have been grounded on can fall outside a narrower cut.

`work/risk_domain_window.py` settles that without a model call. Retrieval is
deterministic, and the previous run recorded which evidence each domain actually
cited, so the harness re-runs retrieval under new settings and asks whether
those passages are still inside the window. On trenbolone:

| window | hydration | prompt characters | cited passages retained |
|---|---|---|---|
| 45 | 12000 | 699,662 | 37 of 37 |
| 45 | 6000 | 591,029 | 37 of 37 |
| **36** | **6000** | **485,837** | **36 of 37** |
| 30 | 6000 | 421,630 | 32 of 37 |
| 24 | 6000 | 355,003 | 29 of 37 |

24 was the first guess and it is the wrong one: the last 18% of the prompt costs
a fifth of the evidence the domains were grounded on. The shipped setting is 36
items and a 6,000-character hydration budget — **31% less prompt for one
passage**. Halving hydration alone drops no items at all, since membership does
not depend on it.

This narrows the *window*, never the search. `metadata.retrieval_limit` still
returns 60 candidates per domain, so nothing became un-findable, and the four
recall-critical objectives keep the full 45: an ester or a dose that is never
retrieved cannot be recovered at any later stage, and a domain concern that
misses one passage usually has another.

**And the same measurement with the model in the loop.**
`work/risk_domain_bench.py` runs the metadata stage twice in one process, seed
pinned, and diffs what each side emitted. On trenbolone:

| | 45 items, 12 KB | 36 items, 6 KB |
|---|---|---|
| metadata stage, seconds | 496.9 | **434.1** |
| of that, risk-domain calls | 212.0 | **185.9** |
| domains emitted | 13 | 13 |
| concerns emitted | 36 | 38 |
| grounded items | 47 | 47 |
| rejections | 61 | 60 |

13% off the stage for no loss: the same thirteen domains, the same forty-seven
grounded items, two more concerns and one fewer rejection. Read the concern
count as unchanged rather than improved — a different window changes the prompt
and therefore the whole sampling path, and this stage is a sampler (three
liothyronine runs once proposed 8, 18 and 5 dose candidates from one index). The
seed makes a configuration repeatable against itself, not comparable across a
prompt change.

Read the retention numbers with their caveat. They compare against what a
previous run cited, so a corpus that has moved since then lowers both columns
together — on this measurement today's 45-item baseline itself recovers 37 of
the 108 passages the August run cited. What the comparison supports is one
setting against another on the same corpus, which is the question being asked.

**Nothing is published because it parsed.** Every item cites evidence and quotes
it, and `dmm/generation/metadata_grounding.py` applies the same gates
`dmm/generation/grounding.py` applies to a promoted claim — the span has to be
in the cited evidence, the numbers have to be in it, the terminology has to be
in it — plus what a structured item needs and a sentence does not: the unit has
to appear in the evidence, an ester name has to, a PK parameter's own wording
has to (a passage reading `Active life: 2-3 days` supports `active_life` and
says nothing about a terminal half-life), and a dose has to describe humans.
Refusals are recorded in `metadata_rejected.json`, never swallowed.

**A dose is checked against the phrase the model quoted, not the whole passage.**
A 1,400-character chunk contains many numbers, and "is this figure somewhere in
the passage" passes almost anything. Four guards, every one of them added after
watching it fail on a real trenbolone run:

| the span said | it was published as | the guard |
|---|---|---|
| "the clinical dose is 50 milligrams every 10 to 14 days" | `100 mg` weekly | the numbers must be in the quoted span |
| "50 mg three times per week … 25 milligrams per week" | `75 mg/week` | one amount per entry: two amounts in the unit means the pairing is ambiguous |
| "if you're 270 or 300 pounds, the same amount in your weekly dose" | `270–300 mg` | the figure must be written *against* the unit; those are body weights |
| "one milligram per one pound of body weight" | `1 mg/week` | a per-weight span is read as the rule it states, or refused |
| "1 mg/lb, therefore a 225 lb person would use 225 mg" | `225 mg/week` | the rule beats the worked example, when the span writes the rule |
| "750 milligrams testosterone intramuscularly weekly" | `750 mg/week` of trenbolone | the clause carrying the amount may not name a different compound |
| `{"unit": "mg/week"}` with no `frequency` | nothing — every dose refused | a unit carrying its own schedule is split, not rejected |
| "my favorite sleep stack is 100 to 200 milligrams of 5-HT" | `700–1400 mg/week` of trenbolone | an amount the span attributes to a named substance must be attributed to *this* compound |

The per-weight rows and the last one matter most. `one milligram per one pound`
recorded as `1 mg` is wrong by a factor of the reader's own body weight — for a
200-pound reader the source said 200 mg and the report said 1. Both per-weight
rows are now handled by reading the rule out of the span deterministically:
`1 mg/lb` is what that source is claiming, it is true for a reader of any weight,
and `225 mg` is an illustration of it for somebody else. The rule has to be
written in the span and has to account for the amount the extractor recorded —
either as the same number with its basis dropped, or multiplied by a body weight
the span itself states — so a passage carrying a rule and an unrelated absolute
dose is refused rather than rewritten into the other claim, and a rule is never
derived by dividing a dose by a weight the passage happens to mention. Where no
rule can be read the entry is still refused, because inferring the unit means
guessing between `mg/lb` and `mg/kg` on the speaker's behalf. The 5-HTP
case is worse still: retrieval returns passages *about* trenbolone, and one
discussing trenbolone-induced insomnia mentioned a sleep-stack dose of something
else entirely. Every other check passed. Only spans that positively name a
substance are checked, since most doses ("50 to 75 milligrams weekly") name none
and correctly inherit whatever the passage is about.

The testosterone row is the same failure without the word "of", found on a live
run: "750 milligrams testosterone intramuscularly weekly" is a real human dose,
correctly quoted, unambiguous, and belongs to a different drug. The clause
carrying the amount now answers the same locality question a route's clause has
always answered.

The last row is not a false claim but a total loss, and it is worth its own note.
On the first live trenbolone run the extractor wrote the schedule into the unit —
`{"unit": "mg/week"}` with no `frequency` on 14 of 17 entries — and `mg/week` is
not a dose unit, so every dose in the report was refused and the frontmatter
published `reported_dosing: []`. The entries were right; the formatting was not.
Splitting `mg/week` into `mg` once a week is exact, the implied schedule goes
through the same wording check every stated schedule does, and a per-body-weight
unit is never split because `mg/kg` is not an amount with a schedule on it.

A duration is deliberately held to the looser, passage-wide standard, since "for
twelve weeks" is routinely the clause next to the amount rather than inside it —
and a duration that fails is dropped rather than costing the entry.

**Routes are a list, and they come from wherever the corpus states them.** A
source saying "50 to 75 milligrams intramuscularly or subcutaneously weekly"
named two routes, and a singular field could hold one of them; it held neither,
because `intramuscular/subcutaneous` matched no vocabulary key. Routes also
reach the top-level `routes` from the dosing pass, since that is the pass whose
passages actually say them — the identity objective reads identity and
formulation material, and the first trenbolone run published `routes: []` while
every one of its dose entries named a route. `injection` is a deliberately
coarser member of that vocabulary meaning "a passage said this is injected and
did not say where"; it is a weaker claim than `intramuscular` and should be read
as one, but it is what the source said and dropping it lost that the compound is
parenteral at all.

**Per-body-weight doses are reported, not refused.** `mg/kg`, `mcg/kg`, `g/kg`,
`IU/kg` and the `/lb` equivalents carry `basis: body_weight`, and pounds are
never converted to kilograms. They normalize to a weekly figure that stays
per-weight — `5 mg/kg/day` becomes `35 mg/kg/week` — and the weight itself is
never resolved, because turning `5 mg/kg` into `400 mg` needs a body mass and
the only place one could come from is an assumption about the reader. `basis` is
what stops a consumer adding a per-kilogram figure to an absolute one.

Removing that unit ban removed one of the three refusals that kept animal dosing
out, so the remaining two were tightened to compensate: for a per-body-weight
dose an animal term **anywhere in the cited evidence** is disqualifying, not
only one in the quoted span.

**Reported and derived stay apart.** The model extracts an amount, a unit and a
frequency; ordinary code multiplies. `50 mg every other day` is 3.5
administrations a week and so `175 mg/week`, emitted under `normalized` with
`derived: true` so a frontend can show both without implying a source wrote the
second. The unit's scale is never converted — `100 mcg/day` becomes `700
mcg/week`, not `0.7 mg/week` — because rewriting the unit to look tidier assumes
every compound is dosed in mass units and moves the figure further from what
anybody said. Normalization is skipped entirely when the frequency is missing,
which is common and correct: `500 mg` with no stated schedule stays `500 mg`.

**The eight dose contexts** are `approved_human`, `off_label_human`,
`clinical_trial`, `case_report`, `observational`, `performance_use_report`,
`community_report`, `author_opinion`. They are constants in
`dmm/generation/metadata.py` rather than configuration, because a consumer
switching on them must not meet a ninth value one morning. Context is read from
the evidence and not from the source type — a transcript can quote a clinical
study and a wiki can summarise prescribing information — and an item whose
context cannot be supported is rejected rather than guessed.

**Animal dosing has no route in, by construction.** Animal literature is
legitimate evidence and stays in the corpus and in the report: a rat study is
good support for a toxicology or renal mechanism, and nothing here removes it.
It is not a reported human dose, and two independent things stop it becoming
one. No context value describes an animal experiment, so there is nowhere to put
it; and a dosing entry is refused when its span carries an animal term, and
refused again when nothing in its evidence indicates a human.

**A dose of zero is not a dose.** "For women the sustainable and tolerable dose
is zero milligrams weekly" is a real thing a source said and worth having, but
rendering it as `0 mg/week` puts it in a list a frontend displays as things
people took.

**Optionality is the default.** Every top-level array is always present and may
be empty; inside an object an unsupported field is omitted rather than nulled.
`esters: []` is the correct answer for metformin, for a peptide and for an oral
tablet, and there is no `none`, `oral` or `n/a` placeholder anywhere. An empty
list always means *this document records no such metadata* — never *this
compound has none*, and an absent monitoring marker means the corpus gave no
reason to watch it, not that nothing happens to it.

For a consuming frontend: render the dosing section as **Reported Dosing**, and
never as a recommended, suggested, optimal or ideal dose — these are records of
what sources said. Hide the ester panel when `esters` is empty rather than
rendering an empty one, and when `reported_dosing` is empty either hide the
section or say "No reported human dosing information is currently indexed",
which is a statement about the index and not about the compound.

Two fields change how a figure must be displayed. `basis: body_weight` means the
number is per kilogram or per pound and is not a dose until a body mass is
applied — show it as "1 mg/lb", never as "1 mg", and never sort or compare it
against an absolute figure. `derived: true` on `normalized.amount_per_week`
means this pipeline computed that number and no source wrote it; show it beside
the reported figure rather than instead of it. `routes` is a list because
sources name more than one, and `injection` in it is the weaker claim "a source
said this is injected without saying where".

`dmm/report_frontmatter.py` is the reference reader. `read()` normalises schema
3, 4 and 5 into the same dictionary, so a consumer never branches on the version
and no existing report has to be regenerated before the application works: a
schema-3 document simply reads back with every structured field empty, and a
schema-4 one keeps the two keys schema 5 removed, and a schema-5 one keeps the
key schema 6 removed.

**`lab_interferences` is gone in schema 6, and the fact it carried is not.**
Across the ten schema-5 reports it fired twice — trenbolone and equipoise — and
both records read `{"marker": "estradiol", "direction": "unknown_direction"}`.
Its direction vocabulary had four values and the only one ever produced is the
one that carries no information. It is not a grounding failure that tuning would recover:
`metadata_raw.json` shows the pass returning `[]` on masteron, omega-3,
clomiphene and metformin, so the model proposes nothing and grounding never gets
a chance to refuse it. The corpus does not discuss assay interference, which is a
fair thing for lifter transcripts and a wiki not to discuss.

A v5 report on disk still carries the key, and the reader still returns it — that
removal is the one where a consumer would actually lose something, so the
pass-through matters rather than being a nicety.

The evidence behind those two records is real, so it moved rather than dying:
`endocrine.assay_interference` is a concern under the risk domain whose pass
already runs, which makes it free — a domain pass is one model call however many
queries feed its window. Two assay queries were added to `endocrine` to reach the
passages, and the number is measured rather than chosen. Endocrine passages the
domain previously grounded on, against assay passages reaching the 36-item
window:

| queries added | tren endocrine | tren assay | eq endocrine | eq assay |
|---|---|---|---|---|
| none | 4/6 | 1/4 | 1/2 | 0/3 |
| **immunoassay, cross reactivity** | **4/6** | **2/4** | **1/2** | **1/3** |
| plus assay interference, false estrogen reading | 3/6 | 3/4 | 1/2 | 2/3 |

Grounding needs one supporting span, not all of them, so the third row buys a
passage worth less than the endocrine one it costs trenbolone. Two it is. The
`none` row is why the queries exist at all: without them equipoise reaches no
assay passage.

Deleting the array itself is a schema bump, and `TODO.md` items 10 and 11 carry
it together with the other outstanding frontmatter change — volumetric dose
units, which `DOSE_UNITS` cannot express, so a fish oil dosed by the tablespoon
has nowhere to land. One bump, one regeneration, both changes.

### Two channels that are built, measured, and off

Narrowing the domain window raised an obvious question: if a passage can fall
outside the cut, can retrieval be made to put the right ones inside it? Two
answers were built for that, and the measurement said no to both on this corpus.
Both ship, both default off, and both are one config value and one harness run
away from being re-tested when the corpus changes.

**An evidence graph over the atomic facts.** `dmm/retrieval/evidence_graph.py`
is a SQLite index — facts, their entity labels, and the risk domains whose
concepts they mention — built from the fact payloads already in Qdrant by
`python rag_pipeline.py graph`, with no model calls. It answers one question:
*which facts naming this compound also mention this domain's concepts?* Those
facts are offered to a domain's retrieval as extra candidates on a channel of
their own, ranked by how many of the domain's concerns they touch.

It is not GraphRAG and deliberately not: no community summaries, no graph walk,
no server, no second extraction pass. And it needs no new ontology, because
`config/metadata_objectives.yaml` already carries a concern vocabulary per
domain — the same spellings grounding checks an emitted concern against, which
is what stops the graph offering candidates for a claim no pass could ground.
The mapping means *this fact mentions a concept this domain covers*, never *this
compound has this risk*; the graph is an index, and the facts it names are the
evidence, arriving with ordinary provenance.

It changed nothing on the partial corpus, and **it changes nothing on the
complete one either — now measured on four compounds.** The first measurement was
discounted as a corpus problem: only 8,475 of 39,652 indexed facts carried any
risk-domain wording, and not one trenbolone fact was linked to `cardiovascular`,
because the fact corpus then covered just 39 of 330 transcripts. That excuse is
gone — the graph now links **37,743 of 168,069** facts through 41,677 domain
links — and the retests say:

| `--graph-candidates 40` | tren | clen | lio | hgh |
|---|---|---|---|---|
| candidates injected | 27 | 5 | 5 | 11 |
| domains touched, of 16 | 11 | 5 | 4 | 7 |
| cited passages rescued | 1 | 0 | 0 | 0 |
| cited passages displaced | 1 | 1 | 0 | 0 |
| net retention, with vs without | 33 = 33 | 6 → **5** | 5 = 5 | 21 = 21 |

Forty-eight candidates across four compounds bought one rescue and two
displacements, and clenbuterol went backwards. So
`metadata.risk_domains.graph.enabled` stays `false`.

**The mechanism, which the retention counts alone do not give.** The graph fired
on every compound — it co-tagged 67, 18, 1 and 24 window slots — but across all
four compounds *not one window item arrived on the graph channel alone*. Every
fact the graph named was already being found by the dense, lexical or entity
channels. The graph is not adding reach to a 36-item window; it is adding fusion
weight to passages already in it, and that reweighting is what displaced a cited
passage on clenbuterol and on trenbolone. `TODO.md` item 8a carries the per-domain
tables and the decision rule these were read against.

**HyPE, hypothetical questions over facts.** `dmm/ingestion/hype.py` writes the
questions each fact answers, embeds them into their own Qdrant collection, and
adds a retrieval channel that resolves a question hit back to its parent fact.
A query phrased the way a reader asks and a fact phrased the way a speaker said
it often do not meet; a question written about the fact meets both.

```powershell
python rag_pipeline.py graph                       # the eligible population
python rag_pipeline.py hype --limit 500            # opt-in, resumable
python rag_pipeline.py hype --naming Trenbolone    # or one compound first
```

The generated question is never evidence. The channel records its hit against
`parent_fact_id` with no text at all, so the retriever's existing hydration
fetches the real fact from the fact store — the question string is never
assigned to an `Evidence`, and a test asserts it appears in no artifact any
stage reads. Generation is opt-in and cached exactly as fact extraction is,
invalidated only by `hype.prompt_version`, and scoped by default to the facts
the graph links to a risk domain — **37,743 of 168,069** now that extraction is
complete, against the 8,475 of 39,652 that scope meant before.

**It has now been measured properly, and it stays off.** The earlier result —
retained cited passages falling from 36 to 28 with questions for 99 facts — was
written down as a *partial-index* defect, curable by generating more. It is not.
Generating questions for one compound at a time makes the index complete over the
population that compound's retrieval draws from, so the objection does not apply
to a scoped measurement. Run that way on three compounds, at complete coverage
each (859 trenbolone, 725 liothyronine, 927 growth hormone domain-linked facts):

| `--hype-top-k` 0 → 10 | tren | lio | hgh |
|---|---|---|---|
| cited passages | 127 | 7 | 27 |
| retained, channel off | 126 | 5 | 21 |
| retained, channel on | 92 | 5 | 23 |
| rescued / displaced | 0 / 34 | 1 / 1 | 3 / 1 |

The bar was *retention rises and nothing is displaced*, and no compound clears
it. Read trenbolone's −34 as churn rather than harm: its baseline artifacts were
produced by this same configuration on the current corpus, so its cited set is a
subset of the channel-off window by construction, and any channel changing 36% of
the window slots displaces a similar share. Liothyronine and growth hormone are
the independent readings — 2026-09-01 baselines, predating the fact ingest — and
they are net 0 and net +2, each still displacing one cited passage.

**The transferable finding is representational.** The channel resolves every
question hit back to its parent *fact*, so it indexes facts and only facts —
chunks have no question representation at all. It can therefore only add fact
candidates, and in a fused window with a fixed item budget that means evicting
chunks. The chunk share of the window fell on every compound (66.5% → 38.4%,
60.4% → 43.4%, 79.9% → 58.7%); every passage HyPE rescued across all three was a
fact (4 of 4) and almost every one it displaced was a chunk (33 of 36). **More
generation cannot change the sign of that** — at complete coverage the effect is
stronger, not weaker — so the ~15.5-hour corpus-wide run is not the missing
piece, and the channel stays gated on `hype.enabled` rather than on the
collection existing.

What the retention harness cannot say is whether the swap costs the reader
anything: it scores a window by resemblance to what a previous run cited, and the
domains cite chunks about 70% of the time, so it penalises a chunk-for-fact swap
for precisely what the swap is. Settling that needs the domain passes re-run and
their output compared. `TODO.md` item 8a carries the per-domain tables, the
procedure, and two cheaper things to try than a corpus-wide generation.

Both channels are named separately in `channel_weights`, in `Evidence.channels`
and in `RetrievalRun.channel_counts`, so `retrieval_results.json` already tells a
BM25 hit from a dense hit from a HyPE hit from a graph hit. That separation is
the point: a channel folded into another's score cannot be measured, and these
two had to be measurable before they could be believed.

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

The metadata stage writes one directory of its own, beside the nine sections:

```text
debug/trenbolone/metadata/
  retrieval_plan.json      every objective and the queries each expanded to
  retrieval_results.json   what each objective retrieved, per channel
  final_evidence.json      the labelled union E1..En, with full provenance
  metadata_raw.json        what each extraction pass emitted, before grounding
  metadata_grounded.json   what survived, with its spans and evidence refs
  metadata_rejected.json   what did not, and the reason
  risk_domain_coverage.json  every risk domain, and whether it was searched,
                           what it retrieved, and whether anything was emitted
  substance_vocabulary.json  what "a different compound" meant on this run
```

`retrieval_results.json` distinguishes every channel a passage was reached by,
including the two optional ones: `hype` for a hit on a question written about a
fact, and `graph` for a fact the evidence graph linked to this domain. That is
how "did the new channel contribute anything" is answered from an artifact
rather than asserted.

`risk_domain_coverage.json` is the one that answers a question the others cannot.
Only positively supported domains reach the frontmatter, so an absent domain has
to be readable as "the corpus did not support it" and never as "no risk here" —
and that is only verifiable if the search itself is recorded. A domain with
`searched: true`, `retrieved: 41` and `emitted: false` was explored and found
nothing.

Those four answer "why is the enanthate missing" in the same way the section
artifacts answer it for a paragraph: never retrieved (`retrieval_results`),
retrieved and not extracted (`final_evidence` against `metadata_raw`), extracted
and refused by grounding (`metadata_rejected`), or present (`metadata_grounded`
→ the frontmatter). Reading them is how the alias defect described above was
found: `metadata_grounded.json` showed three esters merged into one entry that
`metadata_raw.json` proved the extractor had emitted that way.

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

`config/metadata_objectives.yaml` holds the structured-metadata queries and the
spelling policy behind them: ester names and their variants, route and form
synonyms, unit spellings, monitoring markers and their categories, and the
human/animal term lists the dosing gate reads. Everything in it answers "how
might a source have written this", never "what is true of this compound" —
listing an ester there does not mean any compound has one. The vocabularies that
are a consumer contract, notably the eight dose contexts and the PK parameter
names, are deliberately *not* there; they are constants in
`dmm/generation/metadata.py`, so a YAML edit cannot introduce a ninth value a
frontend has never seen.

The metadata model, its temperature and its `num_predict` sit under
`generation.*` beside the other four roles, and `metadata.*` holds the stage's
own limits. Note that `corpus_fingerprint` covers only the four original
`generation.*_model` names and the whole `retrieval` block, so none of these keys
un-skip an already-written bulk report; regenerating for metadata means
`bulk --force`.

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

`tests/test_metadata.py` covers the structured-metadata path, and is mostly
about refusal, because a wrong number in machine-read frontmatter is worse than
a vague sentence in prose — nothing downstream will hedge it. It asserts that an
ester the evidence does not name is rejected, that an unfamiliar ester name
needs two sources before it is promoted, that a clinical-trial dose is not
relabelled as performance use, that a missing frequency stays missing, that
conflicting ranges are neither merged nor averaged, and that the weekly figure
is arithmetic rather than something a model said. Four of its tests exist
because the failure happened on a real trenbolone run: three esters filed as
aliases of one, a dose attributed to an ester called `nitrate` on the strength
of the word appearing nearby, PK figures dropped when the extractor left the
numbers in the span, and markers rejected for vocabulary the corpus plainly
uses. The animal rule is asserted from both directions — no dosing entry, and
the passage still present in the sections' evidence.

`tests/test_frontmatter.py` pins the consumer contract: a schema-3 report still
parses and reads back with the new fields empty, an empty array never becomes a
placeholder, and a compound name containing a quotation mark still produces
valid YAML — which the hand-built frontmatter block it replaced did not.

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

- **Sections restate each other's facts, and no shipped metric measures it.**
  Across the 192 reports, 4,314 pairs of subsections in different sections
  promote the same fact; **94% of those carry titles that do not collide**, so
  `near_duplicate_subsection_titles` sees 6% of the problem. Corpus-wide,
  **21.8% of every promoted fact restates one an earlier section already made**,
  rising with section position — 15% in `mechanism`, 28% in `interactions`, 42%
  in `takeaways` — and 191 of 192 reports carry at least one. It is not caused
  by thin evidence (r = −0.18 against `distinct_documents`) and it is not
  cosmetic: `l-citrulline`'s "Bloodwork and What to Watch" opens by re-explaining
  renal conversion and names no marker.

  Telling the organizer which facts are already stated does **not** fix it
  (`generation.stated_facts`, off): 78% against 79% over five compounds and
  three seeds, improving 7 of 15 paired runs. Where it looked like it worked it
  had renamed the subsections and kept the facts. `work/restatement.py` scores
  this properly — shared source chunk plus embedding cosine ≥ 0.88 — after a
  first attempt using 6-gram overlap reported no duplication at all, because a
  6-gram cannot see a paraphrase.

  One measurement that bears on any fix: the organizer emits **8,343**
  `belongs_elsewhere` entries across the corpus, in all 192 reports, naming
  material it thinks belongs in another section. Nothing consumes the field.
- **`primary_formulation` has never been populated.** 0 of 192 reports, and 0 of
  the 8 that carry any `esters[]` — the only ones where it could apply, since it
  is a pointer into that list. The plumbing is sound: the model returns the key
  as `{}`, `validate_ester` treats an empty proposal as "not offered", and no
  rejection is recorded, so the zero is the extractor declining rather than
  anything failing. Where several forms are equally common — testosterone
  enanthate and cypionate — there is no single usual form to name, which is the
  case for most of the 8. `FORMAT.md` §6.3 now says to treat it as reserved
  rather than available.
- **Two bad ester ids are fixed in the code but still on disk.** `masteron`
  lists `base`, which is not an ester — a base is the unesterified compound. It
  is fully grounded: a wiki table writes "**Compound Ester**: **Drostanolone
  (Masteron) Base**" and the supporting span quotes it verbatim, so every gate
  passed a claim that is faithfully copied and still false. `esters.not_esters`
  now refuses `base` and `suspension` before grounding is even checked, and
  records a rejection so the decision is visible. This is the one place a
  structured field contradicts a source rather than preserving it, on the
  grounds that `esters[]` is a consumer contract and neither is a member of it.
  Separately, `boldenone` lists both `undecylenate` and `undecylinate` — one
  ester twice, a one-letter misspelling — now folded by the variant table.
  **Both reports keep the bad ids until they are regenerated**; a metadata
  change does not invalidate a report, so this needs `bulk --force --slug
  masteron --slug boldenone`.
- Atomic fact extraction is **complete across the corpus**: all 854 sources —
  330 transcripts, 79 wiki pages, 445 catalog records and stack articles —
  carry facts, and `status` reports **168,069 facts** in both the vector
  collection and the lexical fact index with no divergence warning. The
  mixed-granularity state the rest of this section was written against is over;
  what remains is not coverage but what the pipeline does with the coverage.
- **A fact reaching the writer and a fact being promoted are different things,
  and the gap is the real limitation now.** Measured on trenbolone before and
  after the extraction (`work/evidence_breadth.py`, which reads a run's own
  debug artifacts and needs no model calls):

  | | 39 of 330 transcripts | full corpus |
  |---|---|---|
  | evidence items | 405 | 405 |
  | facts in the window | 137 (34%) | 122 (30%) |
  | distinct documents | 286 | 319 |
  | distinct sources | 85 | 60 |
  | promoted details | 82 | 95 |
  | ...citing a fact | 1 (1%) | 12 (13%) |
  | subsection evidence refs | 127 | 184 |
  | ...facts | 8 (6%) | 30 (16%) |

  The fact *share* of the window cannot grow, and reading it as the success
  measure would call this run a regression: the window is a fixed 45 items per
  section, so a four-times-larger fact corpus competes with itself for the same
  405 slots and displaces chunks rather than adding evidence. What moved is what
  the organizer does with those facts — 2.7× at the subsection level and 1 → 12
  at the detail level. That is the premise atomic extraction was built on
  ("a fact is retrieved and judged as a unit") appearing in the artifact for the
  first time. It is one run against one run, and both stages sample, so treat it
  as a direction and not a coefficient.
- **Breadth moved in two directions at once and only one of them is good.**
  Distinct documents rose 286 → 319 while distinct *sources* fell 85 → 60: the
  same report now reads more documents from fewer sources. No metric in the
  stats block names this — `distinct_documents` and `max_items_from_one_source`
  both look healthy — and it appeared at the same moment the fact corpus
  quadrupled, which is consistent with well-covered transcripts each supplying
  many facts. Unexplained, unfixed, and worth a second compound before anyone
  acts on it.
- Getting a fact in front of the writer used to not guarantee the writer used
  it. Grounded claims, hydration, and the post-write check address that; see
  [Grounded claims and hydration](#grounded-claims-and-hydration). On a full
  nine-section trenbolone report all 101 promoted details reached the prose, and
  all four of the figures that motivated the work landed in the section each
  belongs to. The *organizer* was then the stochastic stage — it runs at
  `generation.organizer_temperature: 0.2`, and across five frozen-evidence
  replays of one section the active-life figure was promoted in three, so which
  facts got promoted varied between runs of identical configuration.
  `generation.organizer_seed` pins that, and defaults to `7`: set a different
  integer, or `null`, to change or disable it. Measured over six frozen-evidence replays of
  `trenbolone pharmacokinetics` — three seeded, three not — the seeded plans were
  identical every time (4 subsections, 8 promoted details, same titles) while the
  unseeded ones shared **1 of 23 distinct details** across three runs of the same
  evidence. `work/seed_replay.py` is the harness.
- The metadata stage varied more widely than the organizer did and now has the
  same lever. Two unseeded runs an hour apart over the same corpus produced nine
  grounded doses and three routes, and three doses and none; two seeded runs
  produce byte-identical frontmatter. Nothing was wrong in either unseeded run —
  every entry was grounded — but a bulk run cannot be resumed into a consistent
  corpus of reports while a field moves that far.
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
- Structured metadata covers all nine fields of schema 5. On the trenbolone run
  all sixteen risk domains were searched and thirteen emitted, with `neurologic`,
  `gastrointestinal` and `other` searched and empty — the case the coverage
  record exists to make readable. What has not been measured is breadth: two
  compounds is not 138, and the concern vocabularies have only been checked
  against what one steroid's corpus writes.
- The stage is expensive now, and **the cost has moved from the model to
  retrieval**. A full report is **36m00s** per compound (`wall_seconds` 2159.7,
  77 `llm_calls`), against 26m36s before the extraction and roughly 13 minutes
  before the metadata stage existed. The metadata stage alone is **14m25s** of
  that, against 7m45s. Across the **192** compounds that now clear the evidence
  floor that is about **115 hours** rather than 61, and 30 before that — 83 of
  those hours were budgeted against the pre-extraction count of 138.

  **The run has since happened and cost half that: roughly 50 hours**, 34h19m
  for the last 139 compounds at 14.8m each and 18.4m each over the first 53. The
  36m00s figure was measured on trenbolone, and most of the 192 are supplements
  with a fraction of its evidence, so a per-compound mean taken from the richest
  compound in the corpus overestimates the total by more than two to one. Quote
  the measured 50 hours for planning, not the extrapolation.

  The doubling is not more model work. Of the 14m25s, model time is 8m41s
  (`metadata` 299.6s plus `metadata_risk_domain` 221.8s, the latter in line with
  the 185.9s measured when the window was narrowed), leaving roughly **5m44s of
  pure retrieval and embedding** against a fact collection that went from 39,652
  to 168,069 points. Embedded Qdrant warns about exactly this above 20,000
  points on every run. Measured per channel (`work/retrieval_profile.py`),
  **85.9% of retrieval time is dense vector search and 78% is the fact
  collection alone** — 454.5 ms per query against the chunk collection's 45.4 ms,
  10.0x the time for 11.4x the points. The lexical channels are 0.7%.

  **The lever is not the store deployment, though, and that was the wrong
  conclusion for a while.** A single-query numpy scan over the same 516 MB
  matrix is 33.6 ms, so **93% of each call is qdrant-client Python overhead
  rather than distance math**, and batching one report's 1,335 queries into a
  single matmul takes 1.54s against the 646s measured — 421x, and exact. So the
  cost is the per-query round trip, not the engine, and no ranking question
  arises. `TODO.md` item 6a carries the decision and the sequencing; the
  exclusive directory lock is a separate problem that a read-only copy of
  `storage/` solves without a second process.
  `metadata.risk_domains.enabled: false` still removes 16 retrievals and 16
  calls per compound and renders `risk_domains: []`; `TODO.md` item 7 carries
  the trade.
- Reports on disk are stale with respect to the schema, deliberately. The 32
  reports in `drafts/rag/` are 22 at schema 4 and 10 at schema 5, and each keeps
  that frontmatter until it is regenerated, because `corpus_fingerprint` covers
  the chunking and fact settings, the source hashes, the four model names and the
  retrieval block and nothing else — a metadata or schema change does not
  invalidate a report. `dmm/report_frontmatter.py` reads all four versions and
  carries unrecognised keys through, so a v4 document keeps its two removed keys
  and a v5 document keeps `lab_interferences`, and both stay readable in the
  meantime. The v5 case is the one that matters: those two v4 keys were empty in
  every document ever written, whereas two v5 reports carry a real grounded
  entry under the key schema 6 removed.
- `routes` and `forms` carry a compound-locality check, and it is a
  narrow one. A span that names the compound passes; a span that names a
  *different* compound from `catalog/compounds.json` in the same clause as the
  route or form word is refused; everything else is not judged. So "injectable
  testosterone" no longer supports a route on a trenbolone report, and "potent
  injectable steroid" and "Use: Oral biguanide" still do. The vocabulary is the
  catalog plus the entity labels on retrieved atomic facts, which is what covers
  a research chemical or an ordinary drug the catalog has no record of; that half
  grows with fact extraction, `metadata.locality.use_fact_entities` turns it off
  in one edit, and `debug/<drug>/metadata/substance_vocabulary.json` records what
  a run used. On the trenbolone run it contributed 8 names out of 829. Two things
  it still does not catch, each failing open: a name shorter than six characters
  (`test`, `eq`, `gh` are ordinary words as often as they are names), and a claim
  in a different clause from the term. A term supported by several spans needs
  only one clean one, which is why trenbolone's `injection` survives on "use
  daily injections" while the "inject nandrolone decanoate" span beside it
  carries nothing.
- Atomic facts are trusted as source text, and one in the store is wrong. The
  extractor wrote "Boldanone-deculinate (Equipoise) is post-injection pain free"
  and "Post-injection pain in boldanone-deculinate (Equipoise) occurs unless the
  injection is made into virgin muscle" from the same chunk; the first is the
  conditional with its condition dropped, and it reached a published report as a
  correctly-quoted, correctly-cited piece of evidence. No grounding check can
  catch this, because the fact *is* the evidence. `work/fact_contradictions.py`
  finds 20 candidate pairs of this shape across 4,635 extracted chunks (0.4%),
  of which roughly half survive inspection — so the rate is low and non-zero,
  and the remedy is an extraction-prompt change plus a re-extraction, not a
  downstream filter.
- Spoken and grouped numbers were being read as their parts, which grounded
  doses nobody stated. "two hundred micrograms" became "2 100 micrograms" and
  then grounded a claim of *100* mcg; "twenty five milligrams" grounded 5 mg;
  "1,200 mg" grounded 200 mg; "a 1,000 mg dose" grounded 0. Every one of those
  is a false grounding rather than a missed one — the verifier confirming a
  figure the source never wrote, always understating the dose — which is the
  exact failure this layer exists to prevent. Numerals are now composed, and
  composition is conservative enough that a spoken range like "twenty thirty"
  never becomes fifty. Found on clenbuterol, where a real passage reads "sixty
  to higher then two hundred micrograms".
- A dose is now taken to be human unless something says otherwise, and the
  animal check carries that alone. The gate that required positive evidence of a
  human was refusing this corpus's most characteristic dosing material — a wiki
  protocol table reading "Weeks 1-16: Equipoise, 200-250 mg, E3.5D (400-500mg per
  week)" names no human, and nobody writes one for a horse. Measured across three
  compounds, two of them veterinary drugs, it cost nine distinct human
  performance doses and caught nothing veterinary; equipoise went from 0 grounded
  doses to 10. What remains is graded by proximity — animal wording in or near
  the span (within a 45-character window either side) always refuses, and
  animal wording elsewhere in the evidence refuses a per-body-weight dose
  always and an absolute one only when nothing *near the dose itself* says
  human. That last qualifier was tightened after a further defect: the human
  check originally read the whole cited passage, so one incidental "you" or
  "we" anywhere in a long, conversational chunk could rescue a dose from an
  animal mention nowhere near it — reproduced synthetically (adding one
  unrelated sentence containing "You" flipped a rat-study dose from refused to
  accepted) and then confirmed live in 9 already-published dosing entries
  (all 9 were still correct by luck of this corpus's phrasing, but the
  loophole was real). The human check is now windowed the same way the animal
  check is. On the regenerated equipoise report the animal gate still refuses
  a dose for "horse".
- One report is one sample of the extraction pass, not a fixed reading of the
  corpus. Three liothyronine runs over the same index proposed 8, 18 and 5 dose
  candidates. The grounding pass is deterministic and identical each time — what
  it is handed is not, so a field being thinner in one report than another is
  usually the sampler rather than the corpus or the code.
- A digit in a compound's own name was read as a figure, and a quarter of the
  catalog is named with one — 110 of 434: T3, T4, B12, MK-677, LGD-4033, IGF-1.
  The extra number made a span look like it states two figures, and a span
  stating two figures is refused as ambiguous, so "the half-life of t3 is
  anywhere between 10 to 22 hours" published no half-life at all. A missed
  grounding rather than a false one, but a silent and wide one. Names that lead
  with the digit ("5-HTP") are still read as figures, because no rule separates
  them from "5-day break" without knowing it is a name. Found on liothyronine.
- A dose whose span mentions several amounts used to be refused outright. Only
  the schedule is ambiguous in that case — which of the amounts it belongs to —
  so the schedule is dropped and the amount kept, which blocks the invented
  weekly figure the guard exists for while keeping a figure the source states.
  On liothyronine, whose passages list 12.5, 25, 37.5 and 50 mcg together, this
  was ten of fifteen dose refusals. A range is still refused: two ends picked out
  of a list of amounts is the fabrication itself.
- A marker missing from the vocabulary produces no rejection — it is never
  proposed, so it is never refused, and the field just comes back empty. `tsh`
  was the only thyroid marker, so liothyronine published no monitoring markers at
  all while the corpus states free T3 137 times, free T4 99, total T3 53 and
  total T4 37. Worth knowing when reading any empty array in this schema: it
  means "nothing was recorded", not "the sources say nothing". `marker` and the
  pharmacokinetic `unit` are now closed at the schema level (JSON-schema
  `enum`, built from the live vocabulary on each call) rather than checked
  after the fact, so this specific class of silent gap can no longer occur for
  those two fields — measured live, trenbolone's vocabulary-class rejections
  went from 15 to 0 and growth hormone's from 1 to 0. `evidence_ids` and
  `supporting_spans` are similarly closed against being empty
  (`minItems: 1`), which used to let an item cite nothing at all.
- Rejections that are only a citation mistake — the right fact, attributed to
  the wrong evidence id or the wrong quoted span — can now be repaired without
  a model swap: one extra call per objective with a rejection re-asks the same
  question, showing the model exactly what was rejected and why, and the
  response goes through the identical grounding gates as a first-pass answer.
  Vocabulary gaps and genuinely ungrounded claims are not recoverable this way,
  since the same gates catch them again. On a repeat trenbolone run this raised
  accepted metadata items from 42 to 53 (96% above the pre-session baseline of
  27) once a related bug — a repair reader that started its accumulator empty
  on the second pass, silently discarding first-pass-accepted items in that
  field — was found by manual review and fixed.
- Transcript ASR (Whisper) misspellings that recur across the corpus —
  `trembolone`, `climbutrol`, `primobolin`, and similar — are now corrected at
  ingestion, case-preserving and whole-word only, so a report is no longer at
  the mercy of a compound's name being consistently mis-transcribed in its own
  source material. Applying this correction to the already-indexed corpus
  surfaced a narrower, still-open gap: the on-disk fact cache is keyed by
  chunk, but the ingest loop only rebuilds a *source's* facts from cache when
  every one of its chunks has a cache hit — so a source with even one
  corrected chunk loses all of its indexed facts, not just that chunk's. 75 of
  114 previously fact-extracted transcripts are currently in that state;
  nothing is lost (the cache still holds the facts), it just is not being
  picked up yet. Left as-is for now rather than risking the much larger
  216-transcript extraction job to fix it.
- A schedule's count was matched against a table of spellings, and the table was
  missing the spelling this corpus uses most. It held "3 times per week" and
  "three times a week" but not "three times per week" — 526 occurrences against
  the 76 that worked — and a miss fell through to the generic table, which
  answers *once*. "200 mg three times per week" therefore published 200 mg/week
  behind a quotation that says 600, and "twice per day" (313), "twice per week"
  (211) and "3x/week" (35) failed identically: about 1,538 stated schedules read
  as once against 226 read correctly, every error understating by the count. The
  same class of false grounding as the numerals above, and the largest instance
  of it found so far. The count is parsed now rather than looked up. What the
  parser cannot represent it refuses instead of falling through — a count written
  as a range ("two to three times daily", 114 here) and "five days per week",
  which is a training split in 53 of the 111 places it appears. Found on growth
  hormone.
- The same schedule defect ran the other way on the checking side, and
  overstated instead. `frequency_terms` offered "per week" and "a week" as
  evidence for *any* count, so an extractor claiming `{count: 3, period: week}`
  grounded itself on a span reading "150 mg per week" and published 450 mg/week.
  Those base spellings now stand for count 1 alone; above one the count has to
  appear in the wording. Because the check is soft, an unconfirmed schedule loses
  its weekly figure rather than losing the dose.
- A dose written as a fraction in words used to be refused, and now is not.
  "half a milligram" grounds `0.5`. The objection was real for a naive rule —
  this corpus says "half-life" on nearly every page — so the rule is anchored on
  the article that both fraction shapes carry, "four and a half hours" and "half
  a milligram". Measured over the whole corpus that separates the senses exactly:
  of 3,800 "half"s, 1,293 are "half-life" and not one composes to a number, 2,052
  are bare prose ("about half that of testosterone") and stay prose, and 455 are
  the fractions. Composing only to the whole number had been reading "two and a
  half IUs" as 2.
- Doses written in `units` and in `i.u.` were unreadable, which mattered only
  once a compound dosed in IU was generated. `units` is how this corpus says a
  growth hormone or insulin dose and it was not a spelling of the unit at all; it
  is also how a lab result is written, and that sense is the larger one at 339
  "units per liter" against roughly 74 dosing uses, so the concentration phrase
  is stripped before the unit is looked for. Ten of growth hormone's fourteen
  dose refusals were one of these two spellings.
- `PK_UNITS` had no `minute`, so a peptide's half-life could not be published at
  all: growth hormone's is twenty to thirty minutes, Selank's is two, and the
  first growth hormone report reached the frontmatter with an empty
  `pharmacokinetics` array. The corpus states 28 half-lives in minutes and the
  catalog carries 87 peptides.
- Space-grouped thousands are still read as their parts: "40 000 units" yields 0
  and 40. Left alone deliberately — the corpus holds about twenty of them, and
  "20 250 IU HCG insulin syringes" is *twenty syringes of 250 IU*, so grouping on
  a space would invent more figures than it recovered.
- A brand name of the compound is treated as a foreign substance. One growth
  hormone dose was refused to "serostim or something", Serostim being
  pharmaceutical somatropin; brand names are not in the alias set, and supplying
  them is `--alias` work rather than a grounding change.
- Entity linking leans on each transcript's `drugs_mentioned` summary field plus
  text matching. Those are unreviewed mention labels, so misspelled or ambiguous
  compound names still need aliases supplied by hand through `--alias` or a
  `drafts/catalog-context/<slug>.json` record. Grounding recovers a word that is
  one letter from the report compound's own name — the measured case is a
  transcript writing `Trembolone` — but only for the target compound, and never
  for a word the catalog records as some other substance. There is no fuzzy
  matching between arbitrary compounds and there must not be, and the budget is
  measured rather than chosen: among the 459 catalog words of eight characters or
  more, 7 pairs are one edit apart and 39 are two apart, every pair being two
  different drugs. This corpus writes `Trembolone`, `Tremblone`, `tremolone` and
  `Tremblon` for trenbolone; the first three are recovered or excluded and
  `Tremblon`, at three edits, is not. Supply it with `--alias` if a compound needs
  it.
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

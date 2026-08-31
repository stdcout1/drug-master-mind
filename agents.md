# Agent Instructions

## Scope

- Do not modify `pipeline.py`, finalized `transcripts/`, `reddit_wiki_dump/`,
  or `work/` unless the user explicitly requests it. The wiki dump and the
  transcripts are captured source data; correct them in the loader, not in
  place. `pipeline.py` owns downloading and transcription;
  `work/` holds its resumable in-progress audio, raw transcripts, and summary
  caches for videos that have not finished yet.
- Treat `PED.md` as the source of PED-user goals. It is audience context, not
  drug evidence.
- Preserve pull-request review as the approval mechanism. Do not add document
  status or reviewer fields.

## Pipeline

- `rag_pipeline.py` is the entry point; the implementation lives in `dmm/`.
  It is a separate program from `pipeline.py` and does not modify it.
- The indexed corpus is the authoritative factual source: transcripts, the
  r/steroids wiki, and the clean catalog. Every drug-specific claim in a
  generated report must originate there.
- Ingestion is source-agnostic. A new source means a new loader producing
  `SourceDocument`s; it does not mean touching the chunker, the indexer, or the
  retriever. `chunk_identifier()` hashes a frozen preimage — do not reorder or
  reformat it, or every existing chunk ID changes and the whole corpus
  re-embeds.
- Which wiki pages are indexed is policy and lives in
  `config/wiki_sources.yaml`, not in code. Its `strict` mode fails the build on
  a page no rule covers, so a dump that gains pages cannot silently
  half-index.
- `PED.md` is passed to the planner, coverage checker, organizer, and writer,
  and is never chunked, embedded, or indexed. Do not add it to the corpus, and
  do not let it become the basis for a factual claim about a substance.
  `tests/test_pipeline.py` enforces this.
- Keep the five generation stages separate: planning, coverage, reranking,
  organizing, and writing are distinct calls with distinct prompts. Do not merge
  them into one prompt.
- Retrieval is tuned for recall. When changing limits, prefer retrieving more
  and letting the organizer discard than narrowing the search.
- Tunables belong in `config/pipeline.yaml`, not in code. Section headings and
  objectives belong in `config/report_sections.yaml`. Subsection structure is
  chosen by the organizer per compound and must not be hard-coded.
- Ingestion must stay idempotent: content-hashed IDs, deterministic Qdrant point
  IDs, and manifest-based change detection. Verify with
  `python -m pytest tests/ -q` after touching `dmm/ingestion/`.
- Sections must not restate one another. Three mechanisms keep that true and all
  need to stay wired up: `retrieval.reused_evidence_penalty` down-weights
  evidence an earlier section used, `retrieval.max_items_per_source` stops one
  source filling a section, and the organizer is given the subsection titles
  already written. A few long transcripts otherwise dominate every section's
  retrieval and the report becomes nine versions of one section.
- Fusion scores are combined *within* a query, never summed across queries as
  the ranking. Summing across queries ranks by how generally a passage is about
  the compound: a passage at rank 10 for forty queries beats a passage at rank 1
  for one by roughly thirty times, so the specific answer to a specific question
  never survives. `select_evidence` allocates most of the budget across the
  queries instead. `retrieval.fusion_mode: sum` exists only to reproduce a
  report made before this, and must not become the default again.
- `retrieval.span_reserve` and `retrieval.max_items_per_source` were set by
  measurement, and loosening them partly restores the old failure. Reserve 0.5
  with a cap of 12 was tried on the same compound: it reads deeper on a few
  mechanisms and loses every specific figure the change exists to recover, with
  distinct documents falling from 296 to 270. If a report looks thin on one
  mechanism, that is the intended trade and not a reason to widen the cap.
- Judge a retrieval change on breadth, not on length or on how a report reads.
  Every report has the same evidence count by construction, so `distinct_documents`,
  `max_items_from_one_source` and `evidence_reaching_a_writer` in the stats
  block are the numbers that move. Word count does not discriminate quality: the
  broader trenbolone report is 400 words shorter than the one it replaced.
- Reproduce a fix twice before claiming it, and freeze what you are not
  testing. `rag_pipeline.py replay <drug> <section>` re-runs organizing,
  writing, and the planned-detail check over a saved `final_evidence.json` with
  no retrieval and no embedding, which is the only way to tell an organizer
  change from retrieval drift. The writer runs at `generation.writer_temperature:
  0` with an optional `writer_seed`; the organizer still runs at 0.2, so a plan
  varies between runs even when the evidence does not. Check
  `final_evidence.json`, `outline.json`, and `claim_coverage.json`, not the
  paragraph.
- A retrieval pass keeps a candidate pool wider than its final set, and
  `merge_runs` unions the pools. Truncating to the final size before merging
  makes the coverage loop decorative: its follow-up queries carry no accumulated
  score and lose every comparison against the initial pass. Measured once at 5
  of 474 passages landing.
- The organizer decides structure and which facts must survive, not what a
  section is allowed to know. It sorts unassigned evidence into `reserve`,
  `belongs_elsewhere`, and `irrelevant`; those set backfill order and the label
  the writer sees, never membership. All three are still backfilled
  (`generation.backfill_dispositions`), because the organizer once filed the
  chunk carrying the compound's active life under its exclusions and then wrote
  a coverage note saying no such figure existed. Keep `writer_evidence_limit`
  equal to `organizer_evidence_limit` so nothing is lost to the gap between two
  numbers.
- A `key_detail` is a factual commitment, and it is checked before the writer
  sees it. The organizer quotes spans; `dmm/generation/grounding.py` matches
  them against the cited evidence, requires the detail's numbers to be in that
  evidence (`eight days` grounds `8 days`), and requires
  `generation.claims.min_term_overlap` of its wording to come from there too.
  That last one is what stops "repeated administration causes accumulation"
  being promoted as "steady state is reached over a cycle". Rejections are
  recorded in `outline.json`, never swallowed. Spans are only ever matched
  against `Evidence`, so `PED.md` cannot ground a claim by construction — keep
  it that way rather than adding a rule to a prompt.
- `claims.min_term_overlap` is a backstop, not a paraphrase detector, and
  raising it back toward 0.5 is a mistake that has already been made once. On
  one section the overreach it exists to catch scored 12% and three grounded
  paraphrases scored 31%, 44% and 56%; at 0.5 all three were discarded. A
  paraphrase uses different words — that is what makes it a paraphrase — so what
  this separates is "worded differently" from "about something else". The cost
  of 0.25 is that a garbled name inside an otherwise grounded claim survives
  ("hexahydrobenzyl carbonate (hexabolon)"). Span matching and numeric agreement
  are the gates; this is the floor under them.
- A schema that grows needs its `num_predict` revisited, and a truncated
  structured response is worse than a failed one. Grounded details roughly
  doubled the outline and it began truncating at 2000, but the damage was that
  `extract_json_object` scanned past the cut-off outer object and returned the
  first *subsection* — a dict with no `subsections` key, which reads downstream
  as "the organizer produced nothing" and writes the section as one untitled
  block. It now repairs the outer object in preference to a fragment from inside
  it, and `salvaged_json_responses` in the stats block says when that happened.
  Treat a nonzero count as "raise that role's `num_predict`", not as noise.
- Hydration is rendering, not retrieval. `context_before`/`context_after` have
  been on every chunk payload since ingestion; `format_evidence` now shows them
  under their own labels, budgeted by `generation.hydration.*`. Do not solve a
  "the passage was one sentence short" problem by growing `chunking.chunk_size`
  or by fetching neighbouring chunks — the first re-embeds the corpus, and the
  second collides with the 400-char overlap and `_deduplicate`'s containment
  rule.
- Only organizer-promoted details are checked against the prose. Requiring
  every evidence item to appear turns a report into a fact dump and drags a
  header block's molecular weight into every section that retrieved it. When a
  promoted detail is missing, `generation.claim_repair` revises the section it
  already wrote rather than regenerating it; a re-roll changes every other
  decision the section made.
- When a report is missing something, name the stage before proposing a fix.
  `debug/<drug>/<section>/` distinguishes all of them: `retrieval_plan.json`
  (never searched), `retrieval_results.json` including its `query_rankings`
  (never found, or found and not selected), `coverage_pass_*.json` (never
  noticed), `outline.json` (organizer neither assigned nor promoted it, or
  promoted it and had the claim rejected — see `rejected_details`),
  `writer_evidence.json` and `writer_evidence.txt` (what the writer was handed,
  with what disposition and how much surrounding context),
  `claim_coverage.json` (promoted and then not written), `section.md`.
- Structured metadata is a sixth operation, not a sixth job for the writer.
  `dmm/generation/metadata_extractor.py` runs its own retrieval over the index
  and its own extraction calls; the section writer keeps writing prose. Never
  derive metadata from the generated Markdown. The prose is downstream content,
  and a trenbolone report can be entirely correct while naming one of the three
  esters the corpus documents — which is the whole reason this retrieves
  separately instead of scraping the finished document.
- Metadata retrieval calls the existing retriever with its own queries and its
  own `limit` and overrides nothing else. `span_reserve`,
  `max_items_per_source`, `fusion_mode`, the channel weights and hydration are
  read off the retriever exactly as a section leaves them, and that is what makes
  this path unable to change what a section retrieves. Recall comes from asking
  more questions. `tests/test_metadata.py` fails if those names appear in the
  extractor at all.
- `PED.md` is not passed to the metadata extractor. The objectives already
  encode what a performance-focused reader wants to know; an extractor that
  never receives the document cannot answer from it. Keep that a missing wire
  rather than a sentence in a prompt.
- The eight `DOSE_CONTEXTS` and the PK parameter names are constants in
  `dmm/generation/metadata.py`, not configuration. A consumer switches on them.
  There is no veterinary or animal context and there must not be one: animal
  literature stays legitimate evidence for mechanism and toxicology, and animal
  dosing has no representation to leak into.
- A reported dose is checked against the span the model quoted, not the whole
  passage, and four guards live there. Each was added after a real run
  published something nobody said: numbers must be in the span (`50 milligrams
  every 10 to 14 days` became `100 mg` weekly); a span offering more amounts in
  the unit than the entry uses is ambiguous and refused (`50 mg three times per
  week … 25 milligrams per week` became `75 mg/week`); the figure must be
  written against the unit, or body weights read as doses (`270 or 300 pounds`
  became `270-350 mg`); and a per-body-weight span may not be recorded as an
  absolute amount (`one milligram per one pound` became `1 mg/week`, wrong by a
  factor of the reader's weight); and an amount the span attributes to a named
  substance must be attributed to this compound (a passage about
  trenbolone-induced insomnia mentioned "100 to 200 milligrams of 5-HT", which
  became a trenbolone dose of 700-1400 mg/week). Retrieval returns passages
  *about* a compound, which is not the same as every sentence in them being
  about it. Do not loosen any of these to recover an entry.
  Duration is deliberately held to the looser passage-wide standard and dropped
  rather than failing the entry, because "for twelve weeks" is usually the next
  clause.
- Prompt text competes for attention; a required schema field does not. When a
  field matters, require it in the grammar. A run once returned twelve correct
  dose entries with no `unit` on any of them, and every one was refused.
- Per-body-weight doses are represented, with `basis: body_weight`, and pounds
  are never converted to kilograms. Removing the old unit ban removed one of the
  three refusals keeping animal dosing out, so for a per-weight dose an animal
  term anywhere in the cited evidence disqualifies it, not only one in the span.
  Do not relax that without restoring a third gate.
- Routes and forms answer the same locality question a dose does, by a different
  route. A dose says what it is *of*, so `attributed_substance` reads that; a
  route or a form is a noun phrase ("injectable testosterone", "testosterone
  pellets"), so the clause is read instead and the vocabulary of "some other
  substance" is `catalog/compounds.json` — the record this repository already
  builds, never a hand-written list of words that are not substances. A span
  naming the compound passes; a span naming a different catalog compound in the
  term's own clause is refused; anything else is not judged. One clean span is
  enough for a term, because a term supported by three quotations is supported
  by any of them. A missing catalog turns the check off rather than on, which is
  the opposite of how `load_policy` fails and is deliberate: this list only ever
  removes items, so an empty one must refuse nothing.
- A drug class is a definition, so its span must name the compound. `routes`
  and `forms` fail open when a span names no other compound, which is right for
  them: "inject every other day" in a passage about this compound means this
  compound. A class phrase in the same passage usually belongs to a different
  drug — "run an aromatase inhibitor with it" names nobody — so `drug_classes`
  passes `require_compound_named` to `validate_term` and is refused unless one
  span writes the compound and the class together. Do not relax that to recover
  a class, and do not read a class off `catalog/compounds.json`: `category` and
  `subcategory` are storefront shelves ("Ancillaries / Sleep"), not pharmacology.
- Empty means empty. `esters: []` is the answer for metformin, for a peptide and
  for an oral tablet, and a placeholder such as `none`, `oral` or `n/a` is never
  correct. Top-level arrays are always present; fields inside an object are
  omitted when unsupported, which is the same rule `Evidence.provenance()`
  follows per source type. An empty list says the document records no such
  metadata, never that the compound has none.
- Ester ids collapse case, spacing, hyphens and a leading parent word, plus an
  explicit variant table. Nothing fuzzier. One letter separates a transcription
  error from a different ester, and an extractor asked for aliases has already
  filed `hexahydrobenzylcarbonate` under `acetate` once — an alias now has to
  normalize onto the same id, and an ester attribution on a dose has to name an
  ester the identity pass already accepted.
- `config/metadata_objectives.yaml` is spelling policy, not knowledge. Every
  list in it answers "how might a source have written this". Adding an ester
  name there does not assert that any compound has it, and nothing reaches a
  report because it appears there.
- Atomic fact extraction is expensive (hours for the full corpus) and cached per
  chunk. Keep it resumable: never invalidate the cache except through
  `facts.prompt_version`, and bump that whenever the extraction prompt changes.
  Distinguish that from `FACT_PAYLOAD_VERSION`, which controls how a fact is
  stored: bumping it rebuilds records from cache with no model calls, and it is
  the right lever when the chunk payload changes shape.
- Extraction must stay opt-in. `facts.enabled` defaults to false and
  `ingest --facts` turns it on for one run, because a command whose job is
  "add these transcripts" must never be able to start a day of GPU on its own.
  A no-op ingest takes seconds; if it takes hours, extraction got switched on.
- `--limit` caps the sources a run does work on, not the ones it walks past.
  Counting files walked made repeated runs redo the same first N forever, which
  silently broke incremental extraction.
- The fact cache and the vector store are the record; the manifest reports on
  them. A source counts as extracted because the cache holds an entry for every
  one of its chunks, never because the manifest says so. `MANIFEST_VERSION` 4
  made `load_manifest` discard the file, which erased `facts_indexed` for all
  854 sources while 53,968 extracted facts sat on disk, and every later run
  believed the corpus had no facts. Absence of bookkeeping is not absence of
  data: derive the manifest from the cache, and never let a lost manifest cost
  model calls.
- Both halves of hybrid retrieval must search the same corpus. Their scores are
  fused as though they had, so when the lexical index falls behind the vector
  store nothing fails — results just come from whichever half is complete. The
  fact index sat at 1,502 of 53,566 facts undetected. An ordinary `ingest`
  rebuilds a lexical index it has the whole picture for, and `status` compares
  the two and warns; keep both, and keep the lexical index a subset of the
  store, never a superset.
- Reports are written to `drafts/rag/`. Never write to `drafts/` directly: it
  holds hand-authored drafts, and the two routes must not be able to collide.
- `corpus_fingerprint` covers the four `generation.*_model` names and the whole
  `retrieval` block, and nothing else under `generation`. Changing
  `writer_temperature`, the hydration budgets, or the claim settings therefore
  does not un-skip an already-written bulk report; use `bulk --fresh`. Widening the
  fingerprint would invalidate every report at once, which is why it has not
  been widened.
- Bulk runs must stay resumable and must stay cheap to triage. The ledger is
  JSONL flushed per compound; do not convert it to a single JSON document that a
  killed run would truncate. Triage must not call an LLM, and it must not count
  a compound's own catalog entry or passages that do not name it — both make the
  evidence floor pass everything.
- Bulk output hashes are overwrite authorization, not merely a skip predicate.
  Resume verifies both the Markdown and source dossier against the last
  successful ledger entry. A changed, incomplete, or untracked output pair is a
  conflict: skip it, continue the run, and return a nonzero status rather than
  overwriting it. Later failure, thin, or conflict entries must not erase the
  last successful hashes used for this check.
- `bulk --fresh` regenerates current reports without deleting outputs or
  truncating the append-only ledger, and may replace only files that still match
  those trusted hashes; it must not clear a conflict.
- `bulk --force` is the deliberate escape hatch and does overwrite: it skips the
  conflict check and writes unguarded. Do not route it through the hash guard —
  an escape hatch the protection can veto strands a compound forever, which is
  what a report written by the single-compound `report` command otherwise is.
  Protection stays the default; `--force` must stay explicit and opt-in.
- A bulk run must announce its plan before carrying it out, and the announcement
  must be derived from the same predicate the loop dispatches on, so "N to
  generate" cannot drift from what is generated.
- `raw_data.txt` is a CMS export carrying affiliate URLs, coupon codes, and
  prices. Nothing may read it except `rag_pipeline.py catalog`, which sanitises
  it into `catalog/`. Every other consumer reads the clean artifact, so vendor
  copy cannot become retrievable evidence. `catalog/` is tracked and reviewable;
  `drafts/catalog-context/` is regenerated from it and git-ignored.
- Filter catalog commerce **by field, not by substring**. A keyword sweep
  destroys real content: "promo" is the stem of "promotes", "order" appears in
  "an order of magnitude", and "Per vendor blend concentrations" is a legitimate
  dosing caveat on 29 blend products. The note scrub warns if it matches an
  unexpected number of records, because silently gutting `notes` is invisible.
- `storage/` and `debug/` are generated and git-ignored. Do not commit them.

## Evidence And Context

- Generated prose may explain a mechanism the corpus describes, but must not
  invent studies, numerical results, guidelines, doses, or citations, and must
  not fill a gap from general knowledge of the drug class. Treat output as
  review copy until clinicians verify it.
- Preserve uncertainty and attribution present in the source. Do not turn "may"
  into "does", a speaker's report into a guideline, or a mechanistic rationale
  into a demonstrated human outcome.
- Do not convert descriptive material into individualised dosing instructions or
  personalised recommendations that the source did not contain.
- Preserve source IDs, chunk IDs, locators, source hashes, and draft hashes
  through every stage. The dossier's `draft_sha256` must match the rendered
  Markdown. Provenance is per source type: emit the fields a source actually has
  rather than null-padding every record to one shape.
- Do not treat a keyword match as evidence for a compound interaction, and do
  not replace source-local links with global substring matching.

## Changes

- Change `rag_pipeline.py`, the `dmm/` package, `config/`, and `tests/`.
- Run `python -m pytest tests/ -q`, relevant CLI help or retrieval checks, and
  `git diff --check` after edits.
- Check whether an output path already holds a file before writing to it. Much
  of this repository is untracked, so overwriting is not recoverable from git.
- Stage commits explicitly. `git add -A` would sweep in `transcripts/`, `work/`,
  `reddit_wiki_dump/`, and `raw_data.txt`, none of which are tracked.
- Never remove or revert user-authored files. Remove only obsolete artifacts
  created by this pipeline when they have a clear successor.

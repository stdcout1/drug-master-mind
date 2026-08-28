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
- Reproduce a fix twice before claiming it. The writer runs at temperature 0.4,
  so whether a given figure reaches the prose varies between runs of identical
  configuration; retrieval and selection are deterministic and are what a
  retrieval change is allowed to claim. Check `final_evidence.json` and
  `outline.json`, not the paragraph.
- A retrieval pass keeps a candidate pool wider than its final set, and
  `merge_runs` unions the pools. Truncating to the final size before merging
  makes the coverage loop decorative: its follow-up queries carry no accumulated
  score and lose every comparison against the initial pass. Measured once at 5
  of 474 passages landing.
- The organizer decides structure, not what a section is allowed to know. Its
  `excluded_evidence_ids` are advice; `generation.writer_backfill` tops the
  writer back up to the limit. Keep `writer_evidence_limit` equal to
  `organizer_evidence_limit` so nothing is lost to the gap between two numbers.
- When a report is missing something, name the stage before proposing a fix.
  `debug/<drug>/<section>/` distinguishes all five: `retrieval_plan.json` (never
  searched), `retrieval_results.json` including its `query_rankings` (never
  found, or found and not selected), `coverage_pass_*.json` (never noticed),
  `outline.json` (organizer discarded), `section.md` (writer omitted).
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
- Reports are written to `drafts/rag/`. Never write to `drafts/` directly: it
  holds hand-authored drafts, and the two routes must not be able to collide.
- Bulk runs must stay resumable and must stay cheap to triage. The ledger is
  JSONL flushed per compound; do not convert it to a single JSON document that a
  killed run would truncate. Triage must not call an LLM, and it must not count
  a compound's own catalog entry or passages that do not name it — both make the
  evidence floor pass everything.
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

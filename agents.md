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
- **A known Whisper misspelling is corrected at ingestion, never in the
  transcript files themselves.** `dmm/ingestion/asr_corrections.py` holds a
  small curated `(misspelling, correction)` list (`trembolone` → trenbolone,
  `ketoifen` → ketotifen, `climbutrol`/`clembutrol` → clenbuterol, and similar)
  and `correct_document()` applies it — case-preserving, whole-word only,
  transcript-only — from `Indexer.ingest()` right before `chunk_document()`.
  It is deliberately **not** inside `transcript_loader.py`: that loader commits
  to being read-only, so the correction is a separate, later step, and the raw
  `transcripts/*.json` files stay untouched. `document.sha256` (change
  detection) is computed from the file *before* correction, so this cannot
  affect which sources are considered changed. A misspelling added here only
  reaches an already-indexed transcript on a re-chunk — `ingest --force`, or an
  edit to the transcript itself — never on an ordinary no-op `ingest`.
- **The `FactCache` is chunk-keyed, and a chunk whose text changes gets a new
  chunk ID with no cache entry — but the ingest loop's cache-rebuild check
  (`_facts_cached`) is all-or-nothing per *source*, not per chunk.** A source
  is only rebuilt from cache if *every* chunk of it has a cache hit. So
  correcting a handful of misspelled chunks doesn't just leave those specific
  chunks factless until a future `--facts` run — it strips *every* fact from
  *every* source that contains even one changed chunk, even though the cache
  still holds correct facts for nearly all of that source's other chunks.
  Measured after applying the ASR correction above: 114 transcripts had
  previously been fact-extracted, and only 39 of them still passed
  `_facts_cached` afterward — 75 whole sources lost 100% of their indexed
  facts over a handful of corrected chunks each. Closing this needs a
  chunk-level rebuild (re-extract only the chunks actually missing from
  cache), not a source-level one; no CLI flag does this today, and reaching
  for `--facts` to fix it risks re-extracting every source that was *never*
  cached at all, which is the expensive path this same flag is meant to avoid.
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
- **`corpus.index_transcripts`/`index_wiki`/`index_catalog` control what a run
  considers the corpus to be, not just what that run does work on.**
  `Indexer.ingest()` computes `removed = set(manifest["sources"]) - set(sources)`
  from whatever this run's loaders actually produced, and purges anything not in
  that set — chunks, facts, and its manifest entry — as "no longer present". A
  run started with `--set corpus.index_transcripts=false` to scope fact
  extraction to catalog and wiki *deleted all 330 transcript sources from the
  live index* (Qdrant chunks, Qdrant facts, BM25, manifest), because the run's
  own loaders never produced them. The raw `transcripts/*.json` files and the
  on-disk `FactCache` were untouched — only the derived, already-indexed copies
  were destroyed — but report generation would have had zero transcript
  evidence until this was caught and a plain `ingest` (all three flags at their
  `true` default) re-walked and restored them. Never scope a source type off
  with `--set` on a corpus that already has other source types indexed; if a
  run must touch only some source types, do it on a corpus where the others
  were never indexed, or accept that it will delete them.
- Note also that `--set` is a global flag and must precede the subcommand:
  `rag_pipeline.py --set KEY=VALUE ingest --facts`, not
  `ingest --facts --set KEY=VALUE` — the latter fails argument parsing outright
  rather than silently doing the wrong thing, which at least makes that mistake
  cheap.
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
  change from retrieval drift. All three generative stages have a seed —
  `writer_seed`, `organizer_seed`, `metadata_seed` — and all three default to
  `7`. The metadata stage needed one most: two unseeded runs an hour apart over
  the same corpus produced nine grounded doses and three, with every entry in
  both grounded. Set the organizer seed before comparing
  two plans: unseeded, which grounded details get promoted varies between runs
  even when the evidence does not, and an organizer change is then
  indistinguishable from the stage varying on its own. A seed makes a plan
  repeatable; it does not make it right. Check `final_evidence.json`,
  `outline.json`, and `claim_coverage.json`, not the paragraph.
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
- **A section that copies its evidence is grounded and still wrong, so it is
  measured after the fact rather than gated before it.** Every grounding check
  in this repository asks whether a claim is supported by its evidence, and a
  transcription passes all of them because it *is* the evidence.
  `transcription_ratio` is the other question: the fraction of twelve-word runs
  in the finished prose that also appear in the evidence block. Healthy sections
  sit at 0.01–0.05; a masteron `interactions` section reached 0.81 and published
  transcript filler and a mis-transcribed drug name at a wholly normal word
  count. Keep `generation.transcription.max_verbatim_ratio` above the healthy
  band — 0.30 — because copied *wiki* prose scores 0.27 and reads fine, and
  paying to rewrite it buys nothing.
- **A carried `…` is proof, not suspicion.** `prompts._clip` is the only thing
  that writes that character, and it writes it onto an excerpt it had to cut. One
  in the finished prose means a clipped excerpt was copied, so it triggers a
  rewrite on its own regardless of the ratio. Do not introduce a second source of
  that character, and do not let a cleaner strip it — stripping it would hide the
  evidence of copying while leaving the truncated sentence in place.
- The transcription rewrite runs at `generation.transcription.temperature` 0.4
  rather than the writer's 0.0 on purpose: a retry at zero on a near-identical
  prompt returns the paragraphs that caused the retry. Its result is kept only
  when it has fewer clip markers, or the same number and a lower ratio. A
  rewrite that copies just as much is discarded and the original stands, with
  `verbatim_ratio` still reporting the failure rather than hiding it.
- **Debug artifacts are filed under the report's slug, not the display name.**
  `debug/<slug>/` and `drafts/rag/<slug>.md` name the same report, and `replay`
  resolves the same way. They did not: the writer keyed off `slugify(drug)`, so
  "Clomiphene Citrate (Clomid)" wrote to `debug/clomiphene-citrate-clomid/`
  beside `drafts/rag/clomiphene-citrate.md`, and `replay clomiphene-citrate`
  looked in a directory that did not exist. `hgh` and `liothyronine-t3` are
  split the same way on disk. Pass `slug=` through `build_section`,
  `compose_section` and `MetadataExtractor.extract` rather than re-deriving it.
- The metadata stage's `except Exception` renders the report with every
  structured array empty and puts the reason in `stats["metadata_error"]`. That
  is deliberate and FORMAT.md 9 tells consumers to read that key before
  reporting a field as empty — but it also means a plain `NameError` in the
  debug writer reads downstream as "this compound has no esters". Any test that
  builds a report and asserts on metadata must assert `metadata_error is None`
  first, or a crash arrives as six unrelated content failures.
- `stats["llm_calls"]` counts calls; `stats["llm_attempts"]` counts transport
  attempts, and they differ by exactly `llm_retries`. Both are per report even
  when a bulk run shares one client. Dossiers written before that was true carry
  the process total instead — a nine-section report claiming 1152 calls is
  reading the process, not the report.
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
- **A risk-domain pass reads a narrower window than the other four objectives,
  and both numbers came from measurement.** `metadata.risk_domains.pass_evidence_limit`
  is 36 against `metadata.pass_evidence_limit`'s 45, and the domain hydration
  budget is 6,000 against 12,000. The asymmetry is the argument: identity and
  dosing are where a miss is unrecoverable, while a domain pass checks a supplied
  concern vocabulary against passages its own queries ranked. Measured on
  trenbolone with `work/risk_domain_window.py`, which re-runs retrieval with no
  model calls and asks whether the passages the previous run's domains cited are
  still inside the window: 45/12000 kept 37 of 37 at 699,662 prompt characters,
  36/6000 kept 36 at 485,837, and 24/6000 kept 29 at 355,003. 24 was the first
  guess and it costs a fifth of the grounded evidence for another 18% of prompt.
  Do not narrow this further without re-running that harness, and never narrow
  `metadata.pass_evidence_limit` to match: it is a different question.
- This narrows the window, never the search. `metadata.retrieval_limit` still
  returns 60 candidates per domain. A fix for "the domain missed something" is a
  query or a channel, not a bigger prompt.
- **A hypothetical question is never evidence, and the guard is a missing wire
  rather than a rule.** `dmm/ingestion/hype.py` writes questions about facts and
  indexes them in their own collection; the retrieval channel records its hit
  against `parent_fact_id` with no payload and no text, so `_hydrate` fetches the
  real fact and the question string is never assigned to an `Evidence`. Keep it
  that way. A generated sentence entering the evidence stream is the failure this
  whole repository is built to prevent, and a prompt instruction is not a defence.
- **A partial HyPE index is worse than none**, which is why the channel is gated
  on `hype.enabled` and not on the collection existing. The channel can only lift
  facts that happen to have questions, so a half-generated index systematically
  favours whichever slice was generated first -- the same class of defect as the
  lexical fact index that once held 1,502 of 53,566 facts.
- **But partial coverage was never the real defect, and the flag is not waiting
  on generation.** Measured at complete per-compound coverage (859 / 725 / 927
  domain-linked facts for trenbolone, liothyronine and growth hormone), no
  compound cleared the bar this was held to -- retention rises and nothing is
  displaced. Retained cited passages went 126 -> 92, 5 -> 5 and 21 -> 23, each
  side displacing 34, 1 and 1. The reason is representational. The channel resolves a question hit
  back to its parent *fact*, so it indexes facts and only facts; chunks have no
  question representation at all, so it can only add fact candidates and in a
  fixed-size fused window that evicts chunks. Chunk share of the window fell on
  every compound, 4 of 4 passages it rescued were facts and 33 of 36 it
  displaced were chunks. Generating more makes that stronger, not weaker. If
  this is revisited, change what HyPE indexes or how it is weighted -- do not
  just generate more.
- HyPE generation is opt-in and cached exactly as fact extraction is: one model
  call per fact, `hype.enabled` false by default, invalidated only by
  `hype.prompt_version`. `--limit` caps the facts a run works on and `--naming`
  restricts to one compound, which is what makes "generate for one compound,
  measure, then decide" possible before a corpus-scale job.
- **The evidence graph is an index, not a source.** `dmm/retrieval/evidence_graph.py`
  joins facts to risk domains through the concern spellings already in
  `config/metadata_objectives.yaml`. Reuse that vocabulary rather than adding a
  second ontology file: a concept that maps a fact to a domain here must be one
  some concern under that domain can also accept, or the graph offers candidates
  for claims no pass could ever ground. The mapping means "this fact mentions a
  concept this domain covers", never "this compound has this risk".
- The graph is derived, like the lexical index, and must not fall behind what it
  describes. `ingest` rebuilds it from the same `all_facts` the fact BM25 index
  is built from, `rag_pipeline.py graph` rebuilds it from the fact collection
  with no model calls, and `status` warns when its fact count is below Qdrant's.
  A derived index that silently searches a smaller corpus is a failure this
  project has already paid for once.
- `metadata.risk_domains.graph.enabled` is false, and it is false because it was
  measured rather than because it was untried -- twice, and the second time with
  the coverage excuse spent. The graph now links 37,743 of 168,069 facts, and
  across four compounds it spent 48 candidates to buy one rescue and two
  displacements (tren 33 = 33, clen 6 -> 5, lio 5 = 5, hgh 21 = 21). The channel
  claims a slot in the span allocation like any other query, so an unhelpful
  candidate displaces a useful one -- which is exactly what happened on
  clenbuterol and trenbolone. The mechanism: across all four compounds not one
  window item arrived on the graph channel *alone*. Every fact it named was
  already found by the dense, lexical or entity channels, so it adds fusion
  weight rather than reach. Coverage is no longer a plausible cause, so the
  next move is a design change or nothing -- not another extraction.
- Both new channels are named separately in `channel_weights`, `Evidence.channels`
  and `RetrievalRun.channel_counts`. Do not fold either into another channel's
  score: a contribution that cannot be counted cannot be justified, and both of
  these had to be measured before they could be believed.
- **`Report.stats` counts one report, not the process.** `llm_calls`,
  `llm_retries` and `embedding_api_calls` are deltas taken across `build`, and
  `llm_seconds_by_role` says where the time went. They used to be the client's
  running totals, so bulk dossiers recorded 45, 66, 296 and 1152 calls for the
  same nine sections and no per-compound cost was readable from any artifact.
  Anything added to `LocalLLM` that a report should be charged for needs the same
  snapshot-and-subtract treatment, and every call site passes `role=`.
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
- The eight `DOSE_CONTEXTS`, the PK parameter names, the fourteen `DOSE_UNITS`
  and the sixteen `RISK_DOMAINS` are constants in `dmm/generation/metadata.py`,
  not configuration. A consumer switches on them. There is no veterinary or
  animal context and there must not be one: animal literature stays legitimate
  evidence for mechanism and toxicology, and animal dosing has no representation
  to leak into.
- Nothing is declared in `METADATA_FIELDS` without an extractor behind it.
  `UNPOPULATED_FIELDS` is empty and should stay that way: schema 4 carried four
  permanently empty arrays, two of which were removed in 5 rather than
  implemented, because a placeholder promises a consumer a value nothing is going
  to supply. If a field must be declared ahead of its extractor, name it in
  `UNPOPULATED_FIELDS` so `frontmatter()` and `FORMAT.md` both see it.
- Removing a frontmatter key bumps `REPORT_SCHEMA_VERSION`; renaming or
  repurposing one is not allowed at any version. `dmm/report_frontmatter.py`
  reads every version in circulation and carries unrecognised keys through, which
  is what lets a v4 report on disk keep two keys v5 does not have, and a v5
  report keep the one v6 does not.

  Schema 6 removed `lab_interferences`, and it is the removal to reason from
  rather than v5's. Those two keys were empty in every document ever written, so
  nothing that read them lost anything; this one was populated on two reports, so
  a v5 document carries real content under a key the contract no longer names.
  That is legitimate — the field did not earn its own retrieval objective and
  model call, and the fact moved to `endocrine.assay_interference` where a pass
  already runs — but it is why the pass-through is load-bearing rather than tidy,
  and why "clean up the reader" is the wrong instinct.
- A reported dose is checked against the span the model quoted, not the whole
  passage, and four guards live there. Each was added after a real run
  published something nobody said: numbers must be in the span (`50 milligrams
  every 10 to 14 days` became `100 mg` weekly); a span offering more amounts in
  the unit than the entry uses is ambiguous and refused (`50 mg three times per
  week … 25 milligrams per week` became `75 mg/week`); the figure must be
  written against the unit, or body weights read as doses (`270 or 300 pounds`
  became `270-350 mg`); a per-body-weight span is read as the rule it states or
  refused, never recorded as an absolute amount (`one milligram per one pound`
  became `1 mg/week`, wrong by a factor of the reader's weight); and an amount
  the span attributes to a named
  substance must be attributed to this compound (a passage about
  trenbolone-induced insomnia mentioned "100 to 200 milligrams of 5-HT", which
  became a trenbolone dose of 700-1400 mg/week). Retrieval returns passages
  *about* a compound, which is not the same as every sentence in them being
  about it. Do not loosen any of these to recover an entry.
  Duration is deliberately held to the looser passage-wide standard and dropped
  rather than failing the entry, because "for twelve weeks" is usually the next
  clause.
- **A volumetric dose is a fifth guard, and it is two guards.** `mL` was admitted
  in schema 6 and it has two senses in this corpus far more common than a dose:
  127 `N mg/ml` concentrations and 62 containers ("a 10 ml vial") against 618
  spans in all. Both put a real figure directly against the unit, so every other
  gate passes them — correct quotation, correct number, correct compound — and
  `without_container_volumes` strips both before the amount is read. It applies
  only when the unit being looked for is volumetric, so it cannot change how a
  dose in mg has ever been read. Never add a container word to the `mL` spelling
  table; that would defeat the strip that makes the unit safe.
  The second half is that a volume never reaches `normalized`: `weekly_amount`
  returns nothing for a volumetric unit. The arithmetic is trivial and the result
  is meaningless, because `normalized` is the block `FORMAT.md` tells a consumer
  is safe to sum and a volume is comparable only with another volume of the same
  preparation. A volume is never converted to a mass — the concentration that
  would license it is a separate fact, usually not in the same passage, and that
  is the same reasoning that removed `reported_concentrations` in v5.
- Prompt text competes for attention; a required schema field does not. When a
  field matters, require it in the grammar. A run once returned twelve correct
  dose entries with no `unit` on any of them, and every one was refused.
- A required field does not stop the model choosing its own format for the value.
  A live run wrote the schedule into the unit -- `{"unit": "mg/week"}` with no
  `frequency` on 14 of 17 entries -- and `reported_dosing` came out empty. When a
  refusal reason fires on every entry of a field, suspect the format before the
  extraction: these entries were right. `split_unit_schedule` separates the two,
  and the schedule it implies is grounded like any other. `mg/kg` is never split;
  it is not an amount with a schedule.
- A figure read out of a span rather than supplied by the model has to come from
  a span that names the parameter, and it has to be read with the unit written
  beside it. Both were added after a live run published `half_life: 140 day` from
  a span about a 140 mg implant and `half_life: 72 day` from "detectable over 72
  hours". The evidence containing the word "half-life" somewhere is not the same
  as this quotation being about one.
- A quotation is contiguous, ordered source text, and `span_in` enforces all
  three. Literal containment first; the fallback exists for Whisper's phonetic
  renderings and requires the span's numbers to survive, 85% of its words to be
  present, and 80% of them to be present *in order inside one window*. The
  ordering half was added after a live equipoise run published, as a verbatim
  quotation, "Boldanone-deculinate (Equipoise) is post-injection pain free"
  against a source saying post-injection pain *occurs*. Seven of eight tokens
  matched, so a bag-of-words fallback scored 88%. Reordering is exactly what a
  bag cannot see and exactly what separates a fabricated quotation from a
  mis-heard one.
- A span stitched across an ellipsis is two quotations, not one. Split it and
  verify each fragment: the rest of this module reads amounts and schedules out
  of a span *because* a span is contiguous, and a stitched one can pair a figure
  from one sentence with a frequency from another.
- A term's own quoted span has to contain the term. The evidence mentioning
  `fluid retention` somewhere is not the same as this quotation supporting a
  `fluid_balance` concern, and the dossier shows a reviewer the span as the
  evidence for the item. Each accepted term keeps only the spans that write it.
- **An atomic fact is evidence, so nothing downstream can check it.** Every
  grounding gate treats a fact's text as source text -- spans match against it,
  numbers are read out of it, locality is judged on it -- which means a fact that
  contradicts its own parent chunk is unfalsifiable inside this pipeline. One is
  confirmed in the store: the extractor wrote both "Boldanone-deculinate
  (Equipoise) is post-injection pain free" and "Post-injection pain in
  boldanone-deculinate (Equipoise) occurs unless the injection is made into
  virgin muscle" from a single chunk, and the first reached a published report.
  Fixing it means changing the extraction prompt, which means bumping
  `facts.prompt_version` and re-extracting; do not do that casually.
  `work/fact_contradictions.py` measures the shape.
- **A spelling list in `config/metadata_objectives.yaml` is capped at 24 and the
  cap is silent.** `_term_map` calls `strings(values, limit=24)`, so the 25th
  spelling onward is dropped with no warning, no log line and a passing test
  suite. The `endocrine.assay_interference` list was written at 35 and lost its
  last eleven — including the three phrasings the corpus actually uses, which
  were at the end. Count before adding, and order a list most-specific first so
  that anything the cap eats is the least load-bearing. A concern whose evidence
  stops grounding for no visible reason is this.
- Resolve a proposed vocabulary value through its spelling table, never by key
  lookup. The model is told to read the passage, so it answers with the passage's
  words: `monitoring` lost `c-reactive protein`, `red blood cell count` and
  `AST/ALT/GGT` to a bare `in policy.markers` check while routes and forms had
  resolved through `resolve_terms` since the first run.
- **A dose is human unless something says otherwise.** There is no longer a gate
  requiring positive evidence of a human, and it must not be restored without
  new measurement: it was refusing this corpus's most characteristic dosing
  material -- a cycle template reading "Weeks 1-16: Equipoise, 200-250 mg, E3.5D"
  names no human, and nobody writes one for a horse. Measured across three
  compounds, two of them veterinary drugs, it refused all 12 of equipoise's
  doses, 3 of 16 on trenbolone and 6 of 17 on boldenone, and every one of the
  nine distinct entries it cost was a human performance dose. Not one was
  veterinary. Silence about the species is not evidence of a horse.
- The animal check carries that alone, and it is graded by proximity: animal
  wording *in or near* the quoted span (`PROXIMITY_WINDOW`, 45 chars either
  side — `_window_around()` locates the span in its own source evidence and
  returns the window) always refuses; animal wording anywhere in the cited
  evidence refuses a per-body-weight dose, because `mg/kg` is how nearly every
  animal dose is written; and it refuses an absolute dose too, but only when
  nothing *near the span* indicates a human. That last condition is
  load-bearing -- "animal" appears in a chunk that also says "I would recommend
  everybody to start a little bit lower at maybe 250 to 300 milligrams per
  week", and refusing that for a passing mention is the false rejection this
  feature spends real information on. Do not flatten it into a single scope;
  that variant was measured and it costs plainly human doses.
- **`human_terms` used to rescue a dose from a *whole-passage* human check, and
  that was a real, separately-found bug: it let one incidental "you"/"we"
  anywhere in a long chunk — near-universal in conversational transcripts —
  silently suppress the wider animal-word check regardless of where in the
  passage either word actually sat.** A rat-study dose flipped from correctly
  refused to wrongly accepted just by adding one unrelated sentence containing
  "You" elsewhere in the same passage; the same mechanism was then found live
  in 9 already-published dosing entries (all 9 happened to still be correct, by
  luck of this corpus's phrasing habits — the mechanism was real regardless).
  `human_terms` now only rescues when a human term is *near* the span, using
  the same `PROXIMITY_WINDOW` the animal check uses — it can no longer refuse
  anything, only rescue, and rescuing on proximity rather than presence-anywhere
  is what closes the loophole. Second-person address ("you", "your",
  "everybody") is deliberately in the human list: a transcript talking to a
  listener is talking to a person, and a paper about rats is addressed to
  nobody — but only when it is actually said near the dose in question, not
  merely somewhere in the same chunk.
- A schedule is read from the entry's `frequency` field, then from a unit that
  carries one (`mg/week`), then from the quoted span. All three are grounded
  against the evidence wording afterwards, so none of them asserts a schedule the
  source did not write. Ten equipoise doses published with no weekly figure while
  "/ week" sat in the quotation.
- **A number is read as the number it names, not as its parts.** Number words
  were substituted one at a time, so "two hundred micrograms" became "2 100
  micrograms" and "twenty five milligrams" became "20 5 milligrams" -- and since
  every amount check looks for a figure written directly against the unit, those
  spans went on to *ground claims of 100 mcg and 5 mg*. Digit grouping did the
  same thing: "1,200 mg" read as "1 200 mg" and grounded 200, and "a 1,000 mg
  dose" grounded 0. These are false groundings, not missed ones -- the verifier
  confirming a dose the source never stated, always low. `_numeral_runs`
  composes spoken numerals and `_THOUSANDS` keeps grouped digits whole.
- That composition is deliberately conservative, because two numbers next to
  each other are usually two numbers. Only tens-then-unit ("twenty five") and
  anything a scale word multiplies or continues ("two hundred", "one hundred and
  twenty", "a thousand") join up. A spoken range is written as two bare numerals
  with nothing between them, so "twenty thirty" must never become fifty.
- **A half is a figure.** Composing only up to the whole number read "two and a
  half IUs" as 2 and left "half a milligram" unread entirely -- the same
  understating false grounding, on the corpus's only fraction. It was refused on
  the grounds that a corpus saying "half-life" everywhere would make 0.5
  groundable anywhere, which is true of a naive `half -> 0.5` and false of an
  anchored one. Both shapes carry an article -- "four and a half hours" (890
  occurrences) and "half a milligram" (186, counting "half a cc") -- and over the
  whole corpus that separates the senses exactly: of 3,800 "half"s, 1,293 are
  "half-life" and not one composes to a number, 2,052 are bare prose ("about half
  that of testosterone") and stay prose, and 455 are the fractions. The figure is
  real -- the veterinary span carrying equipoise's horse dose reads "half a
  milligram per one pound".
- A unit may follow its number directly. `term_in` rejected a preceding digit,
  so `20mg` failed the unit check -- on the spelling this corpus uses *most*,
  3,304 glued against 2,222 spaced. The right-hand boundary is untouched, which
  is what still keeps `mg` out of `mgcl`, and a digit-initial needle is
  untouched, which keeps `20` out of `120`.
- **A digit in a compound's name is not a figure.** A quarter of this catalog is
  named with one -- 110 of 434: T3, T4, B12, MK-677, LGD-4033, BPC-157, IGF-1 --
  and reading it as a number made a span state one figure more than it says.
  `_quantity_from_spans` refuses a span stating two figures, so "the half-life of
  t3 is anywhere between 10 to 22 hours" published no half-life at all: it looked
  like {10-22, 3}. The identical sentence with the name spelled out reads
  correctly, which is how it was found. Exclude the *whole* run and not just its
  first digit -- without that "b12" still yielded 2 and "mk-677" still yielded
  77, because the scan restarts inside the name. Names that lead with the digit
  ("5-HTP", 21 of the 174) are deliberately left alone: no rule separates them
  from "5-day break" or "3-week cycle" without knowing it is a name, and refusing
  those would cost real figures to recover rarer ones.
- A hyphen binds a figure to its unit as tightly as a space: "a 36-unit
  Humatrope", "a 200-mg dose", 134 of them here. The unit still has to follow
  immediately, so widening the gap cannot merge a range -- "20-30 mg" reads as
  30 mg either way.
- An initialism written with its periods is the same word. `normalize` cannot
  simply drop periods, because a decimal point has to survive and "2.5" must not
  become "25", so a letters-and-periods run is collapsed on its own: `i.u.` ->
  `iu`, `i.m.` -> `im`. Four of the growth hormone run's fourteen dose refusals
  were "2.5 i.u.'s" and its neighbours, refused for a unit written in every one
  of their spans.
- `units` is a spelling of IU, and the guard on it is the point. It is how this
  corpus says a growth hormone or insulin dose -- "eight units per day", "six
  units of growth hormone" -- and six more of that run's refusals were exactly
  that. It is also how a lab result is written, and *that* sense is the larger
  one: 339 "units per liter" against roughly 74 dosing uses. So `without_lab_units`
  strips the concentration phrase before the unit is looked for. Admitting the
  spelling without excluding the denominator would have bought the fix for a
  missed grounding with a false one, which is the wrong trade in this direction.
- Quantities are one shape or the other, never both. `read_quantity` folded
  `{"value": 75, "min": 75, "max": 350}` down to the range but not
  `{"value": 40, "max": 60}`, which published both keys at once -- against
  FORMAT.md, and leaving a consumer reading `value` seeing 40 where the source
  said 40 to 60. `{"value": 120, "max": 80}` published a value above its own
  maximum. Four of twenty-five reports carried the malformed shape.
- The dosing shorthand is read as a schedule: ED, EOD, E2D through E7D, E3.5D.
  Only EOD was understood, and the corpus writes the others 490 times. E3.5D
  becomes `{count: 2, period: week}` because it is exactly twice weekly and
  `Frequency.every` holds whole days -- an interval that cannot be represented
  exactly is left unread rather than rounded, since rounding E3.5D to "every 3
  days" would publish a weekly figure 14% high while looking just as grounded.
  `ED` is only read against a quantity, because it is also erectile dysfunction:
  of 417 in the corpus 238 sit against a number, 9 mean the condition, and none
  does both.
- **A schedule's count is parsed, never looked up in a table of spellings.** The
  counted schedules were enumerated spelling by spelling and the enumeration was
  missing the corner this corpus uses most: "3 times per week" and "three times a
  week" were both there, "three times per week" was not, and it appears 526 times
  against the 76 of the spelling that worked. A miss fell through to the generic
  table, which answers *once* -- so "200 mg three times per week" published 200
  mg/week behind a quotation that says 600. Measured across the corpus, about
  1,538 stated schedules read as once against 226 read correctly, every error
  understating by the count. An enumerated cross-product is always missing a
  corner; parse the count instead.
- What that parser cannot read, it refuses -- it must never fall through to the
  generic tables, because they answer "once", and once is a figure the source
  contradicts rather than merely one it did not state. Two shapes are refused on
  purpose. A count written as a range ("two to three times daily", 114 here)
  cannot be represented by a single `count`, and both available answers are wrong:
  *once* is outside the range and the upper bound overstates its floor -- the
  same rule E4.5D already follows. And "five days per week" is a *training* split
  in 53 of the 111 places that spelling appears, so a count is never read off
  `days`. The counting noun is what tells the shapes apart, which is why it is
  required of a digit range and optional of a word one ("once or twice per day"
  has no noun to spare), and why a bare digit against a period is read as an
  amount: "20-30/day" is a dose range taken daily, not thirty doses.
- A counted schedule beats a generic one only *on the same period*. "twice a
  day" contains "a day" and is one statement read twice; "three times per week
  ... 25 mg per day" is two statements, and the generic match is the evidence of
  the second one.
- The same rule holds in the checking direction, and it was broken there too.
  `frequency_terms` emitted the shared base spellings -- "per week", "a week" --
  for *every* count, so an extractor's `{count: 3, period: week}` grounded itself
  on a span reading "150 mg per week" and published 450 mg/week. Reading and
  checking failed in opposite directions on the same wording: one understated by
  the count, the other overstated by it. The base spellings are emitted for
  count 1 alone, where "300 mg per week" genuinely says it; above one the count
  has to have been written, in digits, words or the `Nx` form. The check is soft
  -- an unconfirmed schedule drops the weekly figure rather than refusing the
  dose -- which is what makes tightening it safe.
- `animal_terms` is matched as a bag of words against dose evidence, so every
  member has to earn its place against this corpus's *other* senses of the word.
  Six did not and were removed: `calves` and `calf` are a muscle group (324
  occurrences, 261 the muscle, 3 cattle, and across 63 dose-bearing windows not
  one dosed animal); `dog` is Dante Trudel's "dog crap" training method and "hot
  dog"; `pig`, `porcine` and `bovine` name a *source tissue* -- cerebrolysin is
  made from pig brains and collagen from bovine skin -- so they refused doses of
  the very drugs those tissues become. `dogs`, `pigs`, `cattle`, `cow`, `cows`,
  `steer` and `heifer` still cover a dosed animal, and `horses` and `horse` still
  carry the equipoise veterinary prescription this gate exists for.
- A monitoring marker does not have to be a blood test. `body_temperature` is in
  the vocabulary because the corpus instructs it outright -- "prior to the start
  of administering clenbuterol the user should monitor his or her body
  temperature to obtain a normal reading" -- and on a thermogenic that is the
  primary monitoring instruction. It was being refused as an unknown marker.
  `liver_enzymes` is *not* a marker and its refusal is correct: it is a hepatic
  concern id, and ALT, AST, ALP and GGT are the markers.
- When a span states more amounts than the entry uses, drop the *schedule*, not
  the dose. What the span fails to determine is which amount the schedule belongs
  to -- the amount itself is written against the unit right there. The guard
  exists because a garbled span reading "50 milligrams three times per week ...
  25 milligrams per week" had its 25 paired with the other sentence's schedule to
  publish 75 mg/week; dropping the schedule stops that just as completely and
  keeps a true amount, and on that very span the source does say "25 milligrams
  per week". Measured on liothyronine, whose passages enumerate 12.5, 25, 37.5
  and 50 mcg in one breath: ten of fifteen dose refusals were this one. A
  *range* is still refused outright -- two ends picked out of a list of amounts
  is the fabrication itself, and no half of it is worth keeping.
- A marker is listed once however many passages grade it. `relevance` is an
  annotation *on* a marker, not part of which marker it is, and keying the merge
  on it published `tsh` twice on one report -- graded from one pair of passages
  and ungraded from another. Where two gradings contradict, the marker keeps none:
  publishing the first to arrive would pass one source's judgement off as the
  corpus's. `merge_entries` calls an entry's `reconcile` when it has one, which
  is how a type that keys on less than all its fields settles the rest.
- **A vocabulary gap is silent, and that is what makes it dangerous.** `tsh` was
  the only thyroid marker, so the liothyronine run published an empty
  `monitoring` array -- with *no rejection to show for it*, because a marker that
  is not in the vocabulary is never proposed and so never refused. Every other
  defect in this file announced itself in the rejection list; this one looked
  exactly like "the sources say nothing". When a field comes back empty, check
  the vocabulary before believing the corpus. The corpus states free T3 137
  times, free T4 99, total T3 53 and total T4 37.
- The extractor's prompt names markers by example, and that list steers what is
  proposed at least as much as the vocabulary does -- it offered no thyroid
  marker either. A vocabulary entry and its illustration have to move together.
- **`marker` and PK `unit` are now closed at the grammar, not just the
  vocabulary.** Both were free strings validated after the fact against
  `policy.markers`/`PK_UNITS`, so a model spelling one wrong produced a silent
  vocabulary-gap rejection with nothing to fix but the vocabulary. They are now
  `enum`-constrained JSON-schema fields (`pharmacology_schema()`,
  `lab_interference_schema()`, built per call from `self.policy.markers`), the
  same pattern `risk_domain_schema()` already used — Ollama's structured output
  cannot violate the enum, so this class of rejection cannot occur for these
  two fields regardless of prompt wording. Measured live: trenbolone's
  vocabulary-class rejections went 15 → 0, growth hormone's 1 → 0. This does
  not replace `resolve_terms()` or the spelling tables for fields that are
  still free text (`routes`, `forms`, `drug_classes`, ester ids) — those still
  need a spelling caught, not a grammar closed.
- **A citation must not be empty, and that too is a grammar constraint, not a
  validator.** `evidence_ids` and `supporting_spans` now carry
  `"minItems": 1` in the shared provenance schema (`_CITED_EVIDENCE`) —
  deliberately not applied to genuinely optional fields like `aliases` or
  `nuance` (kept on the unconstrained `_STRINGS` schema), since over-applying
  `minItems` there would refuse an item for omitting something it was never
  required to have.
- No bare `t3` or `t4` marker, on purpose. On this compound the bare name is the
  drug and "25 micrograms T3" is a dose, while nobody ever took a dose of *free*
  T3 -- so the qualified names carry the measurement without the collision. The
  `testosterone` marker takes the opposite trade knowingly, and it can, because
  its bare name is not also a unit-bearing dose in most passages.
- `PK_UNITS` carries `minute` for the peptides. A growth hormone half-life is
  twenty to thirty minutes and a Selank half-life is two, and with the smallest
  unit at an hour every one of them was unpublishable -- the growth hormone run
  reached the frontmatter with an empty `pharmacokinetics` array. The corpus
  states 28 half-lives in minutes and the catalog carries 87 peptides, so this is
  a class-wide gap, not one compound's.
- `growth_hormone` is a drug class. The vocabulary had `growth_hormone_secretagogue`
  and `growth_factor` but not the hormone, so the compound's own class -- quoted
  from the evidence as "**Drug Class:** Growth Hormone/IGF-1 Precursor" -- was
  refused as an unknown term. A closed-ish vocabulary drifts most where a family
  is represented only by its derivatives.
- **A rejection can be repaired without a model swap.** After an objective's
  first pass, if it left rejections, one additional "repair" call re-asks the
  same objective with the specific rejected items and their deterministic
  rejection reasons shown back (`REPAIR_ADDENDUM`/`_format_rejected`,
  `dmm/generation/metadata_extractor.py`), asking the model to cite different
  real evidence or drop the claim. The repair response is read through the
  exact same validator as the first pass (`_read_with_repair`) — a repair
  response is never trusted more than a first-pass one. Config-gated
  (`metadata.repair.enabled`, `metadata.repair.max_items`) and counted in
  `StructuredMetadata.repaired`. This recovers the attribution class only
  (right fact, wrong evidence id or span); it cannot recover a vocabulary gap
  or a genuinely ungrounded claim, because the same gates run again.
- **A repair call reads every per-objective field a second time, and a reader
  that replaces instead of accumulates loses the first pass's accepted items.**
  Most of the `_read_*` readers in `metadata_extractor.py` built their local
  accumulator as `accepted = []` — correct on a first pass, but a repair call
  invokes the same reader again, and starting empty a second time discarded
  every item the first pass had already gotten right (or, for
  `_read_risk_domain`, appended a *duplicate* `RiskDomain`/`domain_coverage`
  record for a domain already present, instead of merging into it). Esters was
  the only field that already accumulated correctly. Caught by manual diff
  review during a live probe, not by the test suite — the initial repair tests
  each only exercised one item per field, so replace-vs-accumulate produced no
  observable difference in those specific scenarios. Every reader that seeds a
  local accumulator from a field now seeds it from the field's *current* value
  first (`merge_entries` dedupes safely across both calls), and
  `test_a_first_pass_accepted_dose_survives_a_repair_call_on_a_different_dose`
  is the regression test that would have caught it: a good dose from the first
  pass must still be present after a repair call triggered by a *different*
  rejection in the same objective. Any new per-objective reader must seed from
  the field's current value, not from empty, or it silently reintroduces this.
- Two harnesses replay a finished run without paying for it again, and both
  belong in front of any change to a check. `work/reground_doses.py` re-runs the
  grounding pass over a run's stored `metadata_raw.json` and
  `final_evidence.json`, so a check can be measured against real proposals in a
  second rather than a 25-minute rerun; `work/animal_terms_audit.py` reports what
  each animal term costs and catches over the same material.
- `work/audit_report.py` re-checks a published report from the outside and
  deliberately re-implements rather than imports, so that a finding means either
  the pipeline is wrong or the checker is. That earned its keep twice over: it
  independently reproduced the pipeline's own word-at-a-time numeral bug, and
  separately tokenised "2.5" into 2 and 5 — so a real anavar dose was
  unreadable to it. Keep it independent, and when a check here changes, ask
  whether the same mistake is sitting in there too.
- A known and accepted loss: a name three edits from the compound's own is
  treated as a foreign substance, so "I reduced to 80 micrograms of Climbutrol"
  is refused even though Climbutrol is plainly clenbuterol mis-heard. The
  recovery budget is one edit and the exclusion budget two, and widening either
  to catch this would start admitting real neighbouring drugs -- albuterol sits
  close to clenbuterol in exactly this metric. The refusal is recorded, so the
  loss is visible rather than silent.
- Per-body-weight doses are represented, with `basis: body_weight`, and pounds
  are never converted to kilograms. Removing the old unit ban removed one of the
  three refusals keeping animal dosing out, so for a per-weight dose an animal
  term anywhere in the cited evidence disqualifies it, not only one in the span.
  Do not relax that without restoring a third gate. Note that this gate widens
  by itself when a rule is recovered: an entry that becomes per-body-weight
  answers to the wider scope, which is what keeps veterinary dosing out of the
  recovery path.
- When a source states a per-body-weight rule and then works it out — "1 mg/lb,
  therefore a 225 lb person would use 225 mg" — the rule is the claim and the
  worked numbers illustrate it for one body. `body_weight_rule` reads the rule
  out of the span deterministically and `rule_explains` requires it to account
  for the amount that was recorded, either as the same number with its basis
  dropped or multiplied by a body weight the span itself states. Never derive a
  rule the source did not write: dividing a stated dose by a body weight the
  passage happens to mention produces a per-weight figure nobody claimed.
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
- The catalog does not record research chemicals, brands it spells differently,
  or ordinary drugs from outside this domain, so the entity labels on retrieved
  atomic facts are read as a second substance vocabulary for the same check.
  Precision is what matters there, because a name in that list can only ever
  refuse something: an entity has to look like a name rather than a phrase, must
  not be a word one of the existing vocabularies already accounts for, and must
  have been used by two distinct sources. Grow the stoplist in
  `non_substance_entities:` rather than loosening any of those.
- A word one letter from the report compound's own name is recovered — the
  measured case is a transcript writing `Trembolone` — and nothing else is. The
  asymmetry is the whole safety argument: the compound the report is for is
  already known, so a near-spelling of the *target* is worth recovering while a
  near-spelling of anything else is a different drug. A word the catalog records
  is never a variant. Do not generalise this into fuzzy matching between
  compounds. The budget is measured: among the 459 catalog words of eight
  characters or more, 7 pairs sit one edit apart and 39 sit two apart, and every
  one of those pairs is two different drugs.
- Recovery and exclusion do not get the same edit budget, and the reason is the
  failure direction. Recovering wrongly attributes another drug's claim to this
  compound; declining to enrol a word as foreign only costs a locality check that
  does not run, which is where this check already fails. `RECOVERY_EDITS` is 1
  and `EXCLUSION_EDITS` is 2.
- Never let the report compound's own mis-spellings into the foreign-substance
  vocabulary. A live run enrolled `Trembolone`, `Tremblone` and `tremolone` from
  fact entities and then refused trenbolone's own doses with them — the
  transcription-variant failure arriving through the other door.
- `risk_domains` explores every defined domain for every compound, one domain at
  a time, with queries named after the domain and one extraction call each. A
  generic "list the risks of this compound" returns whatever the retrieved
  passages happened to mention, which is not coverage and cannot be presented as
  any. Only positively supported domains are emitted, so the search itself is
  recorded in `StructuredMetadata.domain_coverage` and in
  `risk_domain_coverage.json` — without that record the field's invariant is
  unverifiable and an absent domain is indistinguishable from an unexplored one.
  An absent domain means the corpus did not support one, never that the compound
  has no risk there.
- A risk domain is a body system and a concern is the thing within it; neither is
  a marker. LDL, HbA1c, hematocrit and ALT are markers and belong under
  `monitoring`, which is why `lipids` and `glucose_metabolism` are marker
  categories and not domains. Keep the three vocabularies disjoint;
  `tests/test_format_doc.py` fails if an id appears in two of them.
- Assay interference is about the measurement, never about the marker. It is
  recorded as the `endocrine.assay_interference` concern, and grounding it
  requires interference wording in the cited evidence — "cross-reacts", "false
  positive", "assay" — because "it raises hematocrit" is the compound doing
  something to the blood and belongs to `risk_domains` and `monitoring`.
- **The array was retired in schema 6 and its content lives in that concern.**
  It fired on two of ten schema-5 reports, both `estradiol` with
  `unknown_direction`, for the price of its own retrieval objective and a model
  call per report. The concern costs nothing, because a domain pass is one model
  call however many queries feed its window. The concern list is now the only
  home for the distinction — `lab_interference_terms` went with the array — so
  keep what it encodes: "artificially elevated" is deliberately absent, because a
  level an exogenous hormone genuinely raised is the compound working, not the
  test failing.
- The two assay queries on the `endocrine` domain are a measured number, not a
  starting point. Queries are retrieval rather than a model call, but they
  compete for the domain's 36 window slots: at four, trenbolone lost a
  previously-cited endocrine passage to buy an assay passage it did not need,
  since grounding takes one supporting span and not all of them. Re-run
  `work/risk_domain_window.py` on trenbolone *and* equipoise before adding a
  third — equipoise reaches no assay passage without these two, so it is the
  compound that says whether they are still earning their slots.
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

### Before believing a measurement

Most of the numbers in `TODO.md` and `docs/ENGINEERING.md` come from ad-hoc scripts in
`work/`, and three separate ones were wrong in ways that changed a conclusion.
The rules below each cost a wrong answer that was acted on.

- **Run a known-positive case through a detector before believing its zero.**
  `work/fact_contradictions.py` could not detect the pair item 5a is named for,
  and reported a rate anyway. A detector that finds nothing and a detector that
  is broken produce the same output.
- **Read the survivors, do not just count them.** Every audit finding
  re-measured in September came back smaller — instructional voice from 91% of
  reports to 7%, its dose-directive claim to a single report — because the
  original counts included false positives nobody had read. Precision on a
  regex over prose is routinely under 50%.
- **A strict similarity measure can say "no duplication" about a paraphrase.**
  6-gram Jaccard put cross-section body overlap at 0.022 and a whole review
  round was run on the conclusion that content was distinct. It was not; the
  same facts were restated in different words, which needs an embedding or
  content-word measure to see.
- **Aggregate at the level the defect lives at.** Cross-section evidence
  overlap looked irrelevant per *report* (0.193 against 0.176) and is 3.2x per
  *subsection pair*. The report-level mean averaged the signal away.
- **A heredoc will silently corrupt a regex.** A word-boundary escape written
  through a bash heredoc becomes a literal backspace (0x08), and the pattern then matches
  nothing while looking correct in the source. This bullet was itself written
  through a heredoc and lost the escape it was describing. Write regexes with the file
  tools, and grep for control bytes if a pattern mysteriously never fires.
- **`generation.organizer_seed` and `generation.writer_seed` are fixed**, so
  repeating a `replay` measures nothing at all. Vary the seed to get variance,
  and expect it to be large: one compound's restatement rate moved 29%, 100%,
  50% across three seeds.
- **`replay` does not reproduce a shipped section even at its own seed.** Known,
  unexplained, and a limit on every prompt comparison made with it.

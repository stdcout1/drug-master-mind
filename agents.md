# Agent Instructions

## Scope

- Do not modify `pipeline.py`, finalized `transcripts/`, existing reviewed drug
  documents, or files outside the drafting pipeline unless the user explicitly
  requests it.
- Treat `PED.md` as the human-readable source of PED-user goals and
  `ped-guidance.json` as its machine-readable companion. Keep them consistent.
- Preserve pull-request review as the approval mechanism. Do not add document
  status or reviewer fields.

## Local RAG Route (current)

- `rag_pipeline.py` is the entry point; the implementation lives in `dmm/`.
  It is a separate program from `pipeline.py`, which still owns downloading and
  transcription and is not modified by this route.
- The transcript corpus is the authoritative factual source. Every drug-specific
  claim in a generated report must originate there.
- `PED.md` is audience context. It is passed to the planner, coverage checker,
  organizer, and writer, and it is never chunked, embedded, or indexed. Do not
  add it to the corpus, and do not let it become the basis for a factual claim
  about a substance. `tests/test_pipeline.py` enforces this.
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
- This route writes only to `drafts/rag/`. Never point `report.output_dir` or
  `report.dossier_dir` at `drafts/` itself; the earlier route owns those paths
  and its drafts are not all tracked in git, so a collision destroys work.
- Sections must not restate one another. Two mechanisms keep that true and both
  need to stay wired up: `retrieval.reused_evidence_penalty` down-weights
  evidence an earlier section used, and the organizer is given the subsection
  titles already written. A few long transcripts otherwise dominate every
  section's retrieval and the report becomes nine versions of one section.
- Atomic fact extraction is expensive (hours for the full corpus) and cached per
  chunk. Keep it resumable: never invalidate the cache except through
  `facts.prompt_version`, and bump that whenever the extraction prompt changes.
- `storage/` and `debug/` are generated and git-ignored. Do not commit them.
- Run `python -m pytest tests/ -q` and `git diff --check` after edits.

## Earlier Drafting Pipeline (retained)

- Run `v2.py` after new finalized transcripts are available.
- Use `retrieve_context.py` to select compact catalog IDs with the full
  `PED.md`, then hydrate source-local passages.
- Use `generate_drug_drafts.py` with the resulting retrieval JSON.
- The generator writes reports section by section. Pass each section its
  relevant catalog field and source ideas: mechanism sections receive mechanism
  content; adverse-effect sections receive `sideEffects`; administration
  sections receive dosage and use context.
- Use `batch_generate_drafts.py` for `raw_data.txt`; process only the compound
  and category arrays and never carry commercial fields into drafting context.
- Run `python batch_generate_drafts.py --model qwen3.5:2b` to generate every
  raw-data compound sequentially. The batch script automatically carries raw
  aliases, section-output token budget, and source slug for its draft artifacts.
- Keep `drafts/<drug>.md`, `drafts/retrieval/<drug>.json`, and
  `drafts/source-dossiers/<drug>.json` together in a review change.

## Evidence And Context

- Keep transcript-derived project context separate from external clinical
  evidence in the dossier and prose.
- Medical-model prose may use established clinical knowledge, but must not
  invent studies, numerical results, guidelines, or citation IDs. Treat it as
  review copy until clinicians verify it.
- Do not treat a keyword match as direct evidence for a compound interaction.
- Preserve source IDs, passage IDs, transcript hashes, and draft hashes.
- Do not replace source-local links with global substring matching.

## Changes

- For RAG-route work, change `rag_pipeline.py`, the `dmm/` package, `config/`,
  and `tests/`. For earlier-route work, change `v2.py`, `retrieve_context.py`,
  `generate_drug_drafts.py`, `batch_generate_drafts.py`, `PED.md`, and
  `ped-guidance.json`. Do not make one route's change inside the other.
- Run `python -m pytest tests/ -q`, relevant CLI help or retrieval checks, and
  `git diff --check` after edits.
- Never remove or revert user-authored or legacy files. Remove only obsolete
  artifacts created by this drafting pipeline when they have a clear successor.
- Check whether an output path already holds a file before writing to it. Much
  of this repository is untracked, so overwriting is not recoverable from git.
- Stage commits explicitly. `git add -A` would sweep in `transcripts/`,
  `work/`, `knowledge-index/`, `evidence-cache/`, and `raw_data.txt`, none of
  which are tracked.

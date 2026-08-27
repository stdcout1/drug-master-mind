# Agent Instructions

## Scope

- Do not modify `pipeline.py`, finalized `transcripts/`, existing reviewed drug
  documents, or files outside the drafting pipeline unless the user explicitly
  requests it.
- Treat `PED.md` as the human-readable source of PED-user goals and
  `ped-guidance.json` as its machine-readable companion. Keep them consistent.
- Preserve pull-request review as the approval mechanism. Do not add document
  status or reviewer fields.

## Drafting Pipeline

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

- Prefer adding or modifying only the new drafting files: `v2.py`,
  `retrieve_context.py`, `generate_drug_drafts.py`, `PED.md`, and
  `ped-guidance.json`, and `batch_generate_drafts.py`.
- Run relevant CLI help or retrieval checks and `git diff --check` after edits.
- Never remove or revert user-authored or legacy files. Remove only obsolete
  artifacts created by this drafting pipeline when they have a clear successor.

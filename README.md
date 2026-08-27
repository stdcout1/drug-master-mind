# Drug Master Mind

Local, source-traceable drafting tools for PED harm-reduction documents. The
repository separates three kinds of input:

- Finalized video transcripts provide trusted project context and reported PED
  goals.
- `PED.md` and `ped-guidance.json` define the audience's goals and the wording
  constraints for known PED contexts.
- DailyMed and PubMed provide external clinical and pharmacology sources.

The generated Markdown is a draft for review through the repository's normal
pull-request process. A merged document is the reviewed invariant.

## Pipeline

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

The new drafting route is separate:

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

## Setup

Required local services and tools:

- Python 3.11+
- Ollama running at `http://localhost:11434`
- `qwen3.5:2b` installed in Ollama
- Internet access for DailyMed and PubMed retrieval

The legacy ingestion program has additional dependencies documented in its
imports, including `yt-dlp`, faster-whisper, Ollama's Python client, and
Pydantic.

## Generate A Draft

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

## Batch Catalog Drafts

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

## Evidence Survey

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

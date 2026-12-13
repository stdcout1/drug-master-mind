# Drug Master Mind

**A retrieval-augmented generation pipeline that writes 192 source-traceable pharmacology reports, and then refuses to let them lie.**

Every sentence in the output traces to a quoted span of a real transcript, wiki page, or catalog record — and a deterministic verification layer, not a prompt, is what decides whether a claim is allowed to survive.

Fully local. No hosted API key, no vector database server, no cloud inference.

```text
157 hours of video  ─┐
79 wiki monographs  ─┼─►  168,069 atomic facts  ─►  per-section hybrid retrieval  ─►  192 reports
434 compound records ┘        14,799 chunks           7 channels, span-allocated      with dossiers
```

---

## The problem this solves

Ask a language model to summarise what a bodybuilding forum says about trenbolone and you get something that reads beautifully and is wrong in the ways that matter: a dose nobody stated, a study nobody ran, a "may" quietly promoted to "does", and a citation pointing at a paragraph about something else.

This project is built around one constraint: **the corpus is the only permitted source of fact, and no model's output is trusted until a non-model check has passed it.**

That check had to be built, measured against real failures, and rebuilt several times. It is the interesting part of the repository.

---

## By the numbers

All figures below are measured from the artifacts in this repository, not projected.

| | |
|---|---|
| **Source corpus** | 854 documents — 330 transcribed videos (157 h), 79 r/steroids wiki pages, 445 catalog records and protocol articles |
| **Index** | 14,799 chunks, **168,069 atomic facts**, 11,290 synthetic questions, 37,562 entities, 41,677 domain links |
| **Output** | **192 reports**, 9 sections each, ~4,400 words average, **842,000 words total**, every one with a matching source dossier |
| **Retrieval** | 130,554 planner queries executed, 7 fusion channels, 405 evidence items per report at a fixed budget |
| **Generation** | 13,557 model calls, **50.7 hours** of measured wall time for the full corpus |
| **Verification** | 2,494 metadata items accepted, **3,157 refused with a recorded reason**, 476 recovered by repair |
| **Tests** | **548 passing** in ~25 s, 11,588 lines, no Ollama required |
| **Code** | **18,137 lines** of pipeline in 41 files, plus 3,884 lines of measurement harnesses |

---

## What makes this hard (and what was done about it)

### 1. Grounding is arithmetic, not a vibe

The organizer stage promotes *key details* — the facts a section must survive with. Each one must quote a span. `dmm/generation/grounding.py` then checks, without a model in the loop:

- the span is **contiguous, ordered** source text (with a phonetic fallback for Whisper output, which still requires 85% of tokens present, 80% *in order inside one window*, and all numbers preserved);
- the detail's **numbers appear in that span** (`eight days` grounds `8 days`);
- enough of its wording overlaps, at a floor of 0.25 — deliberately low, because a paraphrase uses different words, and the floor separates *worded differently* from *about something else*;
- for doses, the figure was **written against the unit**, not adjacent to a body weight;
- for doses, the amount is **attributed to this compound** — a passage on trenbolone-induced insomnia mentioning "100 to 200 milligrams of 5-HT" once produced a trenbolone dose of 700–1400 mg/week;
- a per-body-weight span is read **as the rule it states** or refused, never recorded as an absolute amount.

Every refusal is written to `outline.json` with a reason. Nothing is silently dropped.

### 2. Numbers are read as the number they name

A word-at-a-time numeral substitution turned **"two hundred micrograms" into "2 100 micrograms"** and then grounded a claim of *100 mcg*. "1,200 mg" became 200. "a 1,000 mg dose" grounded **0**.

These are false groundings, not missed ones: the verifier confirming a dose the source never wrote, always low. The fix composes spoken numerals and keeps digit grouping whole — and is deliberately conservative, so a spoken range like "twenty thirty" never becomes fifty.

### 3. A schedule's count is parsed, never looked up

The corpus writes "three times per week" 526 times. The spelling table held "3 times per week" and "three times a week" — 76 occurrences — and a miss fell through to a generic table that answers *once*.

So "200 mg three times per week" published **200 mg/week behind a quotation that says 600**. Across the corpus, roughly **1,538 stated schedules read as once** against 226 read correctly, every error understating by the count.

The count is now parsed. What the parser cannot represent it **refuses** rather than falling through — a count written as a range, and "five days per week", which is a training split in 53 of the 111 places it appears.

The identical bug ran in the *checking* direction, and overstated: the shared base spellings "per week" and "a week" were offered as evidence for *any* count, so a claim of `{count: 3, period: week}` grounded itself on a span reading "150 mg per week". Reading and checking failed in opposite directions on the same wording.

### 4. The vocabulary is closed at the schema, not after the fact

A marker missing from the vocabulary is never proposed, so it is never refused — the field just comes back empty, indistinguishable from "the sources say nothing". Liothyronine published **no monitoring markers at all** while the corpus states free T3 137 times.

`marker` and the pharmacokinetic `unit` are now `enum`-constrained in the JSON schema, built per call from the live vocabulary. Ollama's structured output cannot violate the enum. Measured live: trenbolone's vocabulary-class rejections went **15 → 0**.

### 5. A model's rejection can be repaired without escaping the gates

If an objective leaves rejections behind, one extra call re-asks it with the **specific rejected items and their deterministic rejection reasons** shown back, and the repaired response goes through the identical validator. On a repeat run this raised accepted metadata items from 42 to 53.

It cannot recover a vocabulary gap or an ungrounded claim, because the same gates run again. That asymmetry is the point.

### 6. Retrieval is tuned for recall, and the tuning was measured

The naive pattern — one query, top-5 chunks, straight to the writer — fails when the answer sits in passage 40 of a 150-hour corpus.

Seven channels are fused: chunk-dense, chunk-lexical, fact-dense, fact-lexical, entity, and two that are built, shipped, **and switched off** because measurement said they did not pay.

Fusion scores are combined *within* a query, never summed across queries. Summing ranks a passage by how generally it is about the compound, so a passage at rank 10 for forty queries beats a rank-1 answer 30×, and the specific answer never survives. Measured on trenbolone, three full reports, identical corpus and prompts:

| fusion mode | span reserve | source cap | distinct documents | recovered facts |
|---|---|---|---|---|
| sum | — | — | 203 | 0 of 4 |
| **span** | **0.6** | **8** | **296** | **4 of 4** |
| span | 0.5 | 12 | 270 | 0 of 4 |

The looser setting reads better on a few mechanisms and loses every specific figure the change exists to recover. It stays at 0.6 / 8.

### 7. Dense search: exact, 14× faster, and no recall parameter

A single `VectorStore.search` against the 168,069-fact collection cost **454.5 ms**, of which **33.6 ms** was the arithmetic. 93% of the call was the machinery around the scan — reading the same 516 MB matrix 1,335 times per report to perform 0.34 TFLOP of work.

`dmm/retrieval/matrix_index.py` holds the vectors as one array and scores a whole query batch in a single matmul.

- **311.0 s → 21.9 s across 534 real queries (14.2×)**; a report's retrieval went 778 s → 55 s
- **Exact** — no index structure, no approximation, no recall parameter
- Validated against the shipped path on 48 risk-domain windows across three compounds: **all 48 byte-identical**, zero of 1,728 shared documents carried a different fused score

A Qdrant server with HNSW would have been faster still and *approximate*, which would have put a silent ranking change underneath a corpus whose entire value is that every claim traces to a source. That trade was declined in writing, with the measurement that justified it.

### 8. Reproducibility is a configured property

Three generative stages sample. Two unseeded metadata runs an hour apart over the same corpus produced **nine grounded doses and three** — every entry grounded, and no two reports comparable.

`organizer_seed`, `writer_seed`, and `metadata_seed` all default to `7`. Measured over six frozen-evidence replays of one section, seeded plans were identical every time (same 4 subsections, same 8 details, same titles); three unseeded runs shared **1 of 23 distinct details**.

`rag_pipeline.py replay <drug> <section>` re-runs organizing, writing, and the claim check over a saved `final_evidence.json` — no retrieval, no embedding — so an organizer change is never confused with retrieval drift.

### 9. Ingestion is idempotent, and costs one transcript per transcript

Chunk and fact IDs are content hashes; Qdrant point IDs derive from them. A manifest records each source's SHA-256 with the chunking and embedding settings, so an unchanged transcript is skipped, an edited one is reindexed and its stale chunks removed, and a changed model re-embeds everything.

The manifest is a *report*, not the record. What is extracted lives in a content-addressed fact cache and what is indexed lives in Qdrant — so a lost manifest costs bookkeeping, never model calls. That distinction was learned expensively: a manifest version bump once discarded the file and erased `facts_indexed` for all 854 sources while 53,968 extracted facts sat on disk.

### 10. A section that copies its evidence is grounded and still wrong

Every grounding check asks whether a claim is supported by its evidence. A transcription passes all of them because it *is* the evidence — and one masteron section published transcript filler and a mis-transcribed drug name at a perfectly normal word count.

`transcription_ratio` measures the fraction of twelve-word runs in the finished prose that also appear in the evidence block. Healthy sections sit at 0.01–0.05; the failure scored **0.81**. A carried `…` — the marker the pipeline writes on an excerpt it had to cut — is treated as proof on its own, regardless of the ratio.

---

## Architecture

```text
                    PED.md
                      │  audience context — never chunked, never evidence
                      ▼
              ┌───────────────┐
              │    PLANNER    │   section-specific queries
              └───────┬───────┘
                      ▼
  transcripts ─┐   ┌───────────────────────────────────────────┐
  wiki pages  ─┼──►│  HYBRID RETRIEVAL                          │
  catalog     ─┘   │  chunk/dense · chunk/BM25 · fact/dense     │
                   │  fact/BM25 · entity · (hype) · (graph)     │
                   │  RRF fusion · span allocation · hydration  │
                   └───────────────────┬───────────────────────┘
                                       ▼
                              ┌──────────────────┐
                              │  COVERAGE CHECK  │  names gaps, returns queries
                              └────────┬─────────┘     not answers
                                       ▼
                              ┌──────────────────┐
                              │    ORGANIZER     │  structure + promoted details
                              └────────┬─────────┘     each with a quoted span
                                       ▼
                              ┌──────────────────┐
                              │ GROUNDING CHECK  │  deterministic, no model
                              └────────┬─────────┘
                                       ▼
                              ┌──────────────────┐
                              │  SECTION WRITER  │
                              └────────┬─────────┘
                                       ▼
                              ┌──────────────────┐
                              │  CLAIM CHECK     │  did the prose keep them?
                              │  + repair pass   │
                              └────────┬─────────┘
                                       ▼
                          drafts/rag/<drug>.md  +  source dossier
```

Retrieval, organizing and writing are **five separate calls with five separate prompts** and inspectable artifacts between them. They are never merged into one prompt: a single call is a stage whose failures cannot be attributed.

---

## The report contract

Frontmatter is a typed contract, not decoration — a frontend and a backend are expected to parse it. Schema 6:

```yaml
schema_version: 6
name: Trenbolone
drug_classes: [nortestosterone_derivative, progestin]
routes: [injection, intramuscular, subcutaneous]
esters:
  - id: acetate
    evidence_refs: [E60, E1, E20]
reported_dosing:
  - context: performance_use_report        # one of 8 closed values
    reported_text: start between 60-90mg/day
    dose: {min: 60, max: 90, unit: mg}
    frequency: {count: 1, period: day}
    normalized: {amount_per_week: {min: 420, max: 630, unit: mg/week}}
    evidence_refs: [E2]
pharmacokinetics:
  - {parameter: half_life, min: 3, max: 5, unit: day}
monitoring:
  - {marker: hematocrit, category: hematology}
risk_domains:
  - {domain: hepatic, concerns: [hepatotoxicity, liver_enzymes]}
```

Every value is closed where the meaning is a contract: **8 dose contexts**, **16 risk domains**, **14 dose units**, **8 PK parameters**, **8 PK units**. There is no veterinary or animal context and there must not be one — animal literature stays legitimate evidence for mechanism and toxicology, but a dose given to a rat is not a reported human dose and there is no representation for it to become one.

`FORMAT.md` is written to be sufficient for a consumer outside this repository, and `tests/test_format_doc.py` reads the vocabularies *back out of it* and compares them against the code. A test failure means one edit was made without the other.

Empty means empty: `esters: []` is the correct answer for metformin and for a peptide. `none`, `n/a`, and `oral` are never correct.

---

## Two channels that are built, measured, and off

The most instructive part of the repository may be the two features that were finished and then **switched off**, because the measurement did not support them.

**HyPE** generates hypothetical questions per fact and indexes them in their own collection. A hit resolves to its `parent_fact_id` with no payload and no text, so the question string is never assigned to an `Evidence` — a generated sentence entering the evidence stream is the failure this whole repository is built to prevent, and a prompt instruction is not a defence.

At complete coverage (859 / 725 / 927 domain-linked facts), **no compound cleared the bar**. Retention rose, nothing was displaced, and chunk share of the window fell on every compound, because the channel can only add facts and a fixed-size window evicts chunks.

**The evidence graph** links 37,743 of 168,069 facts to risk domains through the vocabulary already in the config. Across four compounds it spent 48 candidates to buy one rescue and two displacements. Not one window item arrived on the graph channel *alone* — it adds fusion weight rather than reach. So it is off, and the note says the next move is a design change or nothing, not another extraction.

---

## Data quality: scrubbing commerce without gutting content

`raw_data.txt` is a CMS export of 434 compounds carrying real pharmacology *and* affiliate URLs, coupon codes, prices, and image attribution.

Filtering is **by field, not by substring**. A keyword sweep would destroy real content: "promo" is the stem of "promotes", "order" appears in "an order of magnitude", and "Per vendor blend concentrations" is a legitimate dosing caveat on 29 blend products.

- Six commerce fields dropped wholesale: `outlets`, `price`, `priceSize`, `imageCredit`, `imageCreditHref`, `structure`
- Two clause-level scrubs for contamination inside knowledge fields, so the real content around it survives
- **Alias collision detection** — six terms are claimed by two compounds each, and `ala` is the dangerous one: alpha-linolenic acid and alpha-lipoic acid are chemically unrelated. Collisions move to `ambiguous_aliases` and stay out of the entity channel, so one compound's passages cannot be pulled into another's report.
- `catalog/build-report.json` records exactly what was stripped and from which record

The wiki is treated as editorial policy rather than code: `config/wiki_sources.yaml` holds include/exclude globs and **fails the run** on a page no rule covers, so a dump that gains pages cannot silently half-index. It keeps 79 pages and drops 31 — personal cycle logs, homebrew synthesis instructions, duplicates, navigation stubs.

Whisper misspellings (`trembolone`, `climbutrol`, `primobolin`) are corrected **at ingestion**, case-preserving and whole-word only, leaving the raw transcripts untouched. The loader is read-only by design: the original text stays the corpus of record.

---

## Testing

```text
548 passed, 1 warning in 25.22s
```

The suite runs with **no Ollama server**. `tests/conftest.py` substitutes deterministic model stand-ins and keeps a real embedded Qdrant, so the storage layer is exercised for what it is rather than mocked away.

`BlindEmbedder` is the important one: it strips digits and punctuation before hashing, which makes `IGF-1` and `IGF-2` embed identically. That is a deliberate caricature of a real embedding model's weakness with exact identifiers, and it is what lets the tests prove the lexical channel is carrying its share of the work rather than riding along.

Coverage is weighted toward the parts where a bug produces a confident wrong answer rather than an exception: `test_metadata.py` (191 tests) covers the whole grounding surface, `test_claims.py` (43) the claim contract, `test_retrieval.py` (35) fusion and allocation.

---

## Quickstart

```powershell
git clone https://github.com/stdcout1/drug-master-mind.git
cd drug-master-mind
python -m pip install -r requirements-rag.txt

# Local models — no API key at any point
ollama pull nomic-embed-text
ollama pull qwen3.5:9b
```

```powershell
# 1. Build the clean catalog from the CMS export
python rag_pipeline.py catalog

# 2. Chunk, embed, index  (add --facts to extract atomic facts; hours, resumable)
python rag_pipeline.py ingest

# 3. One report
python rag_pipeline.py report trenbolone

# 4. Or the whole catalog, with triage, a resumable ledger and hash-guarded resume
python rag_pipeline.py bulk

# Inspect the corpus rather than generating from it
python rag_pipeline.py status
python rag_pipeline.py search "trenbolone prolactin" --top-k 10
```

Python 3.11+. Everything persists under `storage/`: embedded Qdrant, a BM25 index, an embedding cache, a fact cache, and a manifest.

---

## Repository layout

```text
rag_pipeline.py            CLI entry point — 9 subcommands
pipeline.py                download + transcribe (faster-whisper); separate program

dmm/
  ingestion/               source abstraction, chunker, loaders, fact extractor, indexer
  retrieval/               BM25, hybrid retriever, matrix dense index, planner, coverage
  generation/              5 stages + structured metadata + grounding + claim checking
  models/                  Ollama client, cached local embeddings

config/                    pipeline.yaml · report_sections.yaml
                           metadata_objectives.yaml · wiki_sources.yaml
catalog/                   clean, reviewable compound catalog (434 records, 12 categories)
tests/                     548 tests, 21 files
work/                      25 measurement harnesses — the scripts that produced every
                           number in the docs, kept so the numbers can be re-derived

README.md                  this file
docs/ENGINEERING.md        how each stage works and why, plus measured limitations
FORMAT.md                  the report + dossier contract, sufficient on its own
agents.md                  the hard rules, each attached to the failure that produced it
TODO.md                    ordered execution plan
```

`docs/ENGINEERING.md` is 1,700 lines of "here is the mechanism, here is the measurement, here is what it cost to learn". It was the README; it is now reference material.

---

## Honest limitations

A README that lists no limitations is describing a project nobody has run.

- **Sections restate each other.** 21.8% of promoted facts restate one an earlier section already made, rising to 42% in `takeaways`. Telling the organizer which facts are already stated does not fix it — measured at 78% against 79% over five compounds and three seeds, where it looked like a fix it had renamed the subsections and kept the facts.
- **`primary_formulation` has never been populated** in 192 reports. `FORMAT.md` says to treat it as reserved rather than available.
- **A fact is itself evidence, so nothing downstream can check it.** One confirmed contradiction reached a published report: a conditional quoted with its condition dropped. Measuring that cost a detector that found 20 candidate pairs across 4,635 chunks, and a first version of the detector that could not find the pair it was built for.
- **Roughly 12% of metadata proposals are refused.** Every refusal has a recorded reason; the ratio is published, not hidden.
- **Two bad ester ids are fixed in code and still on disk**, because a metadata change does not invalidate a report.
- **Space-grouped thousands are still read as their parts** ("40 000 units" yields 0 and 40). Left alone deliberately: the corpus holds about twenty, and "20 250 IU HCG insulin syringes" is *twenty syringes of 250 IU*, so grouping on a space would invent more figures than it recovered.

The full list, with measurements and the reasoning for each decision, is in [`docs/ENGINEERING.md`](docs/ENGINEERING.md#current-limitations).

---

## What this project is not

Not medical advice, and not a source of dosing instructions. The output is **draft copy for clinician review through a normal pull-request process**; a merged document is the reviewed invariant, not a generated one.

Prose may explain a mechanism the corpus describes. It must not invent studies, numerical results, guidelines, doses, or citations, and must not fill a gap from general knowledge of the drug class. Preserve the source's hedging — "some people report" does not become "users experience". Descriptive material must not become individualised instruction.

The captured source data — transcripts, wiki dump, CMS export — is **not redistributed**. Republishing third-party video transcripts is not ours to do, and the pipeline treats a missing corpus as a clear error rather than a silent one.

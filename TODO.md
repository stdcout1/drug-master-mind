# TODO

Work that is understood and deliberately not done yet. Each entry says what it
costs and what it buys, so the decision to spend the time can be made with the
numbers in front of it.

## Extract atomic facts for every source

**Status:** 22 of 854 sources have facts. All 22 are transcripts. The wiki and
the catalog have none.

**What exists.** `storage/facts/<source_id>.json` caches the extracted
statements per chunk, so extraction is resumable and already-done work is never
repeated. `ingest --facts` turns extraction on for one run; `facts.enabled` is
false in `config/pipeline.yaml` so an ordinary ingest can never start it by
accident. The 8,668 facts already extracted are indexed and retrieved today.

The 22 that exist were not planned: two `--facts` runs were killed early and
each had committed several sources before dying. That is the mechanism working —
the ledger is per source, so a kill costs at most one source's work.

**What it costs.**

| slice | chunks | ~6 s/chunk |
|---|---|---|
| wiki + catalog + catalog stacks | 2,351 | ~4 h |
| remaining transcripts | ~9,900 | ~17 h |
| **everything not yet done** | ~12,250 | **~20 h** |

Measured on an RTX 4070 with `qwen3.5:4b`. Interrupting is safe and a rerun
resumes; `--limit N` caps the sources a run does work on (work, not files
walked).

**What it buys.** A fact is retrieved and judged as a unit. A chunk is not.
The wiki's trenbolone monograph opens with

```text
**Chemical Formula:** C20 H24 O3  **Molecular Weight of Base:** 270.3706
**Active life:** 2-3 days  **Anabolic/Androgenic ratio:** 500/500
```

followed by a page of prose about the compound's appeal and its 19-nor
derivation. As one 1,400-character chunk, that is mostly background, and the
pharmacokinetics organizer duly excluded it — then recorded in its own coverage
note that no active-life figure was available. As atomic facts, `Active life:
2-3 days` stands or falls on its own.

The wiki is the densest reference material in the corpus and has no facts at
all, which makes it the high-value slice: **do wiki + catalog first**, at about
a fifth of the total cost.

**Sequencing.** This pairs with span allocation (`retrieval.fusion_mode: span`),
and would have been close to useless before it. Under the old summed-RRF
ranking a short, specific fact matches *fewer* queries than a long chunk and so
scores *lower* — extracting facts would have made the material more precise and
less likely to be selected at the same time.

**How to run it.**

```powershell
python rag_pipeline.py ingest --facts             # resumable; the cache is respected
python rag_pipeline.py ingest --facts --limit 25  # bounded, to measure the rate first
```

Check progress with `Get-ChildItem storage/facts | Measure-Object` — one file
per source that has been extracted.

**There is no way to do the wiki first today, and one trap not to fall into.**
`Indexer.loaders()` runs transcripts, then catalog, then wiki, in that fixed
order, and `--limit` caps the sources a run works on in that same order — so a
limited run spends its whole budget on transcripts and never reaches the wiki.

Do **not** reach for `corpus.index_transcripts: false` to skip past them. That
flag controls what is *indexed*, not what is extracted: with transcripts
disabled the manifest reports 330 sources as vanished and the next ingest
deletes 12,453 chunks from the store.

Doing the high-value slice first therefore needs a small change first — an
extraction filter by source type (`ingest --facts --source-type wiki`), which
skips chunks rather than dropping sources and leaves the manifest alone. Worth
writing before spending the 20 hours, since it is the difference between 4 hours
to the material that matters most and 17 hours of transcripts ahead of it.

## Make the organizer's fact selection reproducible

**Status:** the writer half is done. The organizer half is now the variable one.

"Make the writer use the specific figures it is given" is closed. The organizer
promotes grounded `key_details` into the plan, each checked against the evidence
it cites; the writer receives them above its evidence block as commitments; and
`claim_coverage.json` says afterwards whether the prose kept them, with a narrow
repair pass when it did not. `generation.writer_temperature` is `0` and
`generation.writer_seed` exists. See **Grounded claims and hydration** in
`README.md`.

Measured on a full nine-section trenbolone report, same corpus, same models:

| | before | after |
|---|---|---|
| `Active life: 2-3 days` | absent | Pharmacokinetics |
| `Anabolic/Androgenic ratio: 500/500` | absent | Overview, A:A ratios |
| `Molecular Weight of Base: 270.3706` | absent | Overview, chemical identity |
| hexahydrobenzocarbonate half-life | present | Pharmacokinetics |
| **the four facts this file opened for** | **1 of 4** | **4 of 4** |
| planned details represented | n/a | 101 of 101 |
| grounded claims rejected | n/a | 0 |
| distinct documents | 288 | 296 |
| distinct sources | 68 | 67 |
| most items from one source | 8 of 45 | 8 of 45 |
| evidence reaching a writer | 405 of 405 | 405 of 405 |
| words | 7,867 | 6,544 |

Each of the four landed in the section it belongs to: the molecular weight and
the A:A ratio in Overview rather than being dragged into Pharmacokinetics
alongside the active life they share a header block with. That distinction is
the whole point of promoting details by relevance instead of requiring every
number in an evidence item.

The word count is the cost, and it is a real one: 17% shorter. The retrieval
breadth numbers are unmoved, so this is the writer saying less per fact, not the
report reading less material.

**What is left.** The organizer runs at `generation.organizer_temperature: 0.2`
with no seed, so *which* facts it promotes varies run to run. Across those three
replays the active-life figure was promoted every time; the
hexahydrobenzocarbonate half-life was promoted once. Every detail that was
promoted survived into the prose, so this is now a planning variance, not a
writing one — and it is visible in `outline.json` rather than only in the
paragraph.

Leads, cheapest first: an `organizer_seed` alongside the writer's, which makes a
plan reproducible but does not make it better; raising
`generation.claims.max_per_subsection` from 4, which buys coverage at the cost
of the "short list of things that must survive" framing; or giving the organizer
the section objective's named properties as an explicit checklist to answer one
at a time, which is what the prompt currently asks for in prose.

Worth measuring before spending on any of them, since the failure this file was
opened for no longer reproduces.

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

## Finish the structured metadata fields

**Status:** seven fields extract and ground; four render as empty arrays.

`esters`, `reported_dosing`, `routes`, `forms`, `primary_formulation`,
`pharmacokinetics` and `monitoring` are extracted by
`dmm/generation/metadata_extractor.py` and checked by
`dmm/generation/metadata_grounding.py`. `reported_concentrations`,
`risk_domains`, `lab_interferences` and `source_disagreements` are in
`METADATA_FIELDS` and render as `[]` in every report, so the frontmatter
contract is complete and a consumer written against it today does not need
changing when they arrive.

**What it costs.** One more extraction pass, or an extension of the existing
`identity` and `pharmacology` passes. The retrieval is already there:
`{drug} concentration` and `{drug} mg per ml` are in the identity objective and
their passages are already retrieved and shown to that pass. So this is a
schema, a prompt section, and a validator each — roughly what `monitoring` cost,
which was small.

**What it buys.** `risk_domains` is the one with a use case outside a single
report: tags like `cardiovascular` and `hematologic` are what would let another
application show overlapping concerns across several compounds, which no amount
of prose can support. `lab_interferences` is the narrowest and the most
valuable per entry — a compound that makes an immunoassay read falsely high is
something a reader needs before they interpret a result, not after.

`reported_concentrations` needs one decision first: its `context` is not one of
the eight `dose_context` values (an underground-lab concentration is not a dose
report), so it needs its own small vocabulary rather than borrowing that one.

**One measured gap to close with it.** On the trenbolone run the extractor
proposed `kidney`, `liver` and `liver function` as monitoring markers. Those are
organ systems rather than markers and were correctly rejected — but they are
exactly what `risk_domains` is for, so the material is being found and currently
has nowhere to go.

## Per-body-weight dosing: extract the rule, not the worked example

**Status:** the units are supported. One extraction preference is not reliable.

`mg/kg`, `mcg/kg`, `g/kg`, `IU/kg` and the `/lb` equivalents are in `DOSE_UNITS`,
carry `basis: body_weight`, and normalize to a weekly figure that stays
per-weight (`5 mg/kg/day` → `35 mg/kg/week`). Pounds are not converted to
kilograms. Refusing to represent these was refusing to report what a source
said, which is the wrong kind of caution.

**What is left.** When a passage states a rule and then works it out —
"no more than one milligram per pound of body weight, so at 225 pounds that is a
maximum of 225 milligrams a week" — the rule is the claim and the worked numbers
illustrate it. The prompt asks for the rule; the extractor still tends to return
the example, so trenbolone records `225 mg/week` rather than `1 mg/lb`. Both are
things the source said, so nothing published is false, but the entry is less
general than the claim behind it and a reader at 180 pounds is shown a figure
computed for somebody else.

Leads: an explicit worked-example clause in the schema (`derived_from_rule`), or
a deterministic post-check that spots "X per pound … so at Y pounds that is Z"
and prefers the first. The second is more in keeping with the rest of this
feature, since it is pattern work rather than judgement.

**What the animal gate now rests on.** Removing the unit ban removed one of
three refusals, so the remaining two were strengthened: for a per-body-weight
dose an animal term anywhere in the cited evidence is disqualifying, not just one
in the quoted span. Worth re-measuring on a compound whose corpus is mostly
veterinary — boldenone is the obvious candidate — before assuming it holds
everywhere.

## Compound locality: three cases that still fail open

**Status:** routes, forms and dose amounts are all locality-checked. The check on
routes and forms is narrow on purpose, and its gaps are known.

A route or a form is refused when the clause containing it names a different
compound from `catalog/compounds.json` and does not name this one. That closed
the measured failure — `injection` on a trenbolone report grounded by "injectable
testosterone", and `injectable_oil` grounded by "injection of oil-based
testosterone". Three things it does not catch, each chosen to fail open because a
false rejection costs real information and a miss only costs one unchecked span:

- **A substance the catalog has no record of.** The catalog is 434 compounds and
  the corpus is about those compounds, so this is narrow, but a passage naming a
  research chemical, a brand the catalog spells differently, or an ordinary drug
  outside the PED domain is not recognised.
- **A name shorter than six characters.** `test`, `eq` and `gh` are ordinary
  words at least as often as they are names, and refusing a route because a span
  contains the word "test" would cost more than it saves. The consequence is that
  a span naming only a short alias goes unchecked.
- **A claim in a different clause.** "Oral tablets, unlike insulin injections"
  keeps its `oral`, which is right — but so does a sentence where the other
  compound genuinely owns the route and a comma happens to sit between them.

Leads: the first is the only one worth work, and the work is a second vocabulary
rather than a smarter matcher — the entity labels already on fact payloads
(`entities` in `FACT_PROVENANCE`) name substances the catalog does not, and are
already in the index.

**One thing this check made visible.** The dose-amount check refuses on the
compound's own name when a transcript mis-hears it: a trenbolone dose was
rejected because the span read "250 milligrams Trembolone per week" and
`Trembolone` matches nothing. That is the fuzzy-matching problem this feature
avoids everywhere else, and the same one letter separates a mis-transcription
from a different compound — but for the *report's own compound name* the risk is
not symmetric, and a per-compound spelling-variant list in the catalog context
would recover these without loosening anything general.

## Bulk reports do not regenerate for metadata

**Status:** understood and deliberately left.

`corpus_fingerprint` covers the four original `generation.*_model` names and the
whole `retrieval` block, and nothing else. `generation.metadata_model`,
everything under `metadata:`, and `REPORT_SCHEMA_VERSION` are all outside it, so
every report already written stays "current" and a bulk run skips it. Existing
drafts keep their schema-3 frontmatter until they are regenerated.

That is the right default. Widening the fingerprint would invalidate every
report at once, which is exactly why it has not been widened before, and
`dmm/report_frontmatter.py` reads both schema versions so nothing is broken in
the meantime.

Regenerating for metadata is `python rag_pipeline.py bulk --force`, at roughly
thirteen minutes a compound over 138 compounds that clear the evidence floor —
about thirty hours, three model calls per compound more than before. Worth
doing once the four remaining fields land, rather than twice.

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

# TODO

An ordered execution plan, not a list of unrelated known issues. Each entry says
where it stands today, what is left, why it is worth doing, what it measured,
and the traps that are already known — so the decision to spend the time can be
made with the numbers in front of it.

**Read the order as a dependency chain.** Items 1 to 5 change what a report
contains or how reproducibly it is produced. Item 6 is compute, not
architecture. Item 7 pays the one expensive regeneration, once, after everything
above it has stopped changing the output. Doing 7 earlier means doing it twice.

**Item 2 is done.** It is kept in place rather than deleted because it is the
worked example the rest of the plan refers back to: a grounded field, extracted
in an existing pass, with a locality rule chosen for the way that particular
field fails. Item 1a is the same problem at fifteen times the size.

**Engineering and compute are different kinds of work and stay apart.** Items
1–5 are code, schema and tests, measured in hours of editing. Item 6 is a GPU
running unattended for a working day, measured in wall-clock time and safe to
interrupt. Item 7 is a multi-day machine run that must not start until the
schema is final.

One scheduling constraint ties item 6 to the rest: embedded Qdrant holds an
exclusive directory lock, so an extraction run blocks `report`, `replay`,
`search` and `status` for its whole duration. Items 6 and 7, and any measurement
in 1–5 that needs retrieval, are serial with each other whatever the plan says.

---

## 1. Finish structured metadata

**Status:** seven of the nine intended fields extract and ground. Two are
declared placeholders with no extractor. Two further fields currently in the
schema are being dropped rather than implemented.

`routes`, `forms`, `primary_formulation`, `esters`, `reported_dosing`,
`pharmacokinetics` and `monitoring` are extracted by
`dmm/generation/metadata_extractor.py` and checked by
`dmm/generation/metadata_grounding.py`. `risk_domains` and `lab_interferences`
are in `METADATA_FIELDS` and `UNPOPULATED_FIELDS` in
`dmm/generation/metadata.py` and render as `[]` in every report.

**The final field list is nine, in this render order:**

```text
routes
forms
primary_formulation
esters
reported_dosing
pharmacokinetics
monitoring
risk_domains
lab_interferences
```

**Two fields leave the schema entirely.** `reported_concentrations` and
`source_disagreements` are to be removed, not implemented. A permanent empty
placeholder is worse than an absent key: it promises a consumer a value that
nothing is going to supply. Neither has an extractor, a grounding rule or a
vocabulary, and `reported_concentrations` never resolved its one open question —
its `context` is not one of the eight `DOSE_CONTEXTS` (an underground-lab
concentration is not a dose report), so it would have needed a second small
vocabulary of its own before a line of it could be written. Delete both instead.

**What the removal touches.** Do not edit any of it ahead of the
implementation; this is the list to work through when it lands.

| file | what changes |
|---|---|
| `dmm/generation/metadata.py` | `METADATA_FIELDS` drops two names; `UNPOPULATED_FIELDS` empties as 1a and 1b land; `RISK_DOMAINS` is revised (see 1a) |
| `dmm/generation/report_builder.py` | `REPORT_SCHEMA_VERSION` — see the schema-version decision below |
| `dmm/report_frontmatter.py` | reads `METADATA_FIELDS`, so it follows automatically; check `normalize()` still round-trips an existing v4 document |
| `FORMAT.md` | §3 version table, §5 key table ("Eleven keys… Ten are always present"), §6.8 "The four declared-but-empty arrays", §10 vocabulary table |
| `README.md` | the `schema_version: 4` example block under **Structured metadata**, and the "four remaining fields" wording under **Current limitations** |
| `tests/test_format_doc.py` | `test_every_metadata_field_is_described`, `test_the_declared_but_unpopulated_vocabularies_are_documented_exactly`, `test_the_documented_schema_version_is_the_one_reports_carry` |
| `tests/test_frontmatter.py` | the literal `SCHEMA_4` fixture block, `test_unpopulated_fields_are_empty_lists_not_placeholders`, `test_the_current_schema_version_is_four` |
| `tests/test_metadata.py` | the four-key assertion in `test_the_frontmatter_parses_and_carries_every_key` (~line 1936) |

`README.md` and `FORMAT.md` are accurate about today's behaviour and are
deliberately left alone until then. They go stale the moment the constants
change, and the same commit must fix them; `tests/test_format_doc.py` checks the
document against the constants and fails if it does not.

**The schema-version decision, to be made during implementation.** Removing a
key from v4 is not the kind of change v4 promised: `FORMAT.md` §3 tells a
consumer that "the keys documented here are not renamed or repurposed across
versions" and that an unknown version above 4 is "4 plus unknown extras". Two
defensible answers — bump to schema 5 and document 4 as a version that carried
two keys nothing ever filled, or treat an always-empty array as never having
been part of the contract and leave the number alone. Prefer the bump; it costs
one constant and a table row, and it is the honest description of what happened.
23 of the 25 reports in `drafts/rag/` carry v4 frontmatter today and keep their
two dead keys until item 7 regenerates them — `normalize()` carries
unrecognised keys through rather than dropping them, so they stay readable
either way.

**One measured gap this closes.** On the trenbolone run the extractor proposed
`kidney`, `liver` and `liver function` as monitoring markers. Those are organ
systems rather than markers and grounding correctly rejected all three — but
they are exactly what `risk_domains` is for. The material is being retrieved
already and currently has nowhere to go.

### 1a. Risk domains

**This is a retrieval and extraction operation of its own, not another field
appended to an existing generic metadata prompt.** Systematic coverage is the
point of the feature, and a generic instruction —

```text
list the risks of this compound
```

— cannot deliver it: what comes back is whatever the passages in front of the
model happened to mention. The pipeline must explore **every defined domain for
every compound**, one domain at a time, with queries named after the domain.

**The vocabulary is broad systems, not markers.** Approximately:

```text
cardiovascular    hematologic       hepatic            renal
metabolic         endocrine         reproductive       neurologic
psychiatric       sleep             respiratory        dermatologic
musculoskeletal   gastrointestinal  injection_related  other
```

Review this against the existing `RISK_DOMAINS` constant before writing
anything. Today's constant is thirteen values and includes `lipids` and
`glucose_metabolism`, which are the exact granularity the design principle
rejects: LDL, HDL, glucose, HbA1c, hematocrit, ALT and AST are markers, and a
marker belongs under `monitoring` or in concern-level metadata beneath a domain,
never as a top-level domain. Those two most likely fold into `metabolic`. The
proposed list also adds `sleep`, `respiratory`, `musculoskeletal` and
`gastrointestinal`, which the current constant has no home for. `FORMAT.md` §6.7
already tells a consumer that marker categories and risk domains are different
vocabularies and must not be conflated; keep that true.

`RISK_DOMAINS` is a closed vocabulary and stays a constant in
`dmm/generation/metadata.py`, for the reason every closed vocabulary here does:
a frontend switching on it must not meet a new value one morning because
somebody edited a YAML file. The per-domain *queries* are corpus spelling policy
and belong in `config/metadata_objectives.yaml` beside the existing `identity`,
`dosing` and `pharmacology` objectives.

**Each domain gets its own retrieval objectives.** Cardiovascular exploration
should deliberately search for concepts such as:

```text
blood pressure
cardiac remodeling / hypertrophy
arrhythmia
endothelial effects
thrombotic effects
atherosclerotic risk
```

Renal: kidney injury, renal function, proteinuria / albuminuria, filtration
markers. Hepatic: hepatotoxicity, cholestasis, hepatic injury, liver enzymes.
And so on for every defined domain — a domain with no query list of its own is a
domain that is not really being explored.

**The invariant is that every domain was explicitly searched.** That is not the
same as every domain appearing in the report. Only positively supported domains
are emitted into frontmatter, and absence keeps the meaning every other array in
this block has:

> the indexed corpus did not provide sufficient evidence for this report to
> record it

and never:

> this compound has no risk in this domain.

**Coverage has to be recorded, or the invariant is unverifiable.** Store enough
per domain in the dossier and the debug output to tell a searched-and-empty
domain from one that was never explored:

```json
{
  "searched": true,
  "evidence_found": 0,
  "emitted": false
}
```

`_write_debug` in `dmm/generation/metadata_extractor.py` already writes
`retrieval_plan`, `retrieval_results`, `final_evidence`, `metadata_raw`,
`metadata_grounded` and `metadata_rejected` for exactly this reason — the
per-domain record is one more artifact in the same spirit, and
`StructuredMetadata.objectives` is where the per-objective query lists already
reach the dossier.

**Shape**, conceptually; the concern vocabulary and schema can be settled during
implementation:

```yaml
risk_domains:
  - domain: cardiovascular
    concerns:
      - blood_pressure
      - cardiac_remodeling
    evidence_refs:
      - E31
      - E84
```

Every emitted domain and every concern under it must be source-grounded through
`dmm/generation/metadata_grounding.py` like everything else in the block. A
domain name that appears because the model knows the drug class is precisely the
failure this repository exists to avoid.

**Two traps.** Metadata retrieval calls the existing retriever with its own
queries and its own `limit` and overrides nothing else — `span_reserve`,
`max_items_per_source`, `fusion_mode`, the channel weights and hydration all
come off the retriever exactly as a section leaves them, and
`tests/test_metadata.py` fails if those names appear in the extractor at all.
Sixteen domains must not become the reason that changes. And sixteen domains is
sixteen more retrievals and at least sixteen more structured calls per compound,
which is a real addition to the per-compound cost item 7 has to pay 138 times;
measure one compound before assuming the existing estimate still holds.

### 1b. Lab interferences

Implement after risk domains, and keep it narrow. This records cases where a
compound alters or interferes with the *interpretation* of a laboratory result —
assay interference, a falsely high or falsely low measurement — and it is
distinct from three neighbouring things it will otherwise absorb:

- an actual physiologic change in the marker (that is the compound doing
  something, not the assay misreading it);
- an ordinary monitoring recommendation (that is `monitoring`);
- general organ-system risk (that is `risk_domains`).

`LAB_DIRECTIONS` already exists as a closed four-value vocabulary —
`falsely_high`, `falsely_low`, `unreliable`, `unknown_direction` — and is
documented in `FORMAT.md` §6.8. Require evidence grounding, and require the
direction or interference type wherever the source supports one.

This is the narrowest field in the block and the most valuable per entry: a
compound that makes an immunoassay read falsely high is something a reader needs
*before* they interpret a result, not after.

---

## 2. Populate `drug_classes` — done

**Status:** implemented and tested. Left in place as an item because the plan
below depends on it: it is the working example of a grounded field that is not
part of the `METADATA_FIELDS` block, and item 1a's `risk_domains` is the same
shape of problem one step harder.

**What landed.** `drug_classes` was hard-coded `[]` in
`dmm/generation/report_builder.py`. It is now read by the identity pass, exactly
as the plan called for: no fourth model call, one more array on
`IDENTITY_SCHEMA`, one more section in `IDENTITY_PROMPT`, and a vocabulary of 50
canonical ids in `config/metadata_objectives.yaml` under `drug_classes:`. It is
grounded by `validate_term` beside routes and forms, and rendered as a base
field beside `aliases` — `StructuredMetadata.frontmatter()` does not emit it,
because it belongs at the top of the block where schema 3 declared it.

**The vocabulary is measured, not invented.** Every id is a class the corpus
actually writes. The count that settled the shape: `anabolic steroid` appears
544 times across the wiki and the catalog and the fully spelled `anabolic
androgenic steroid` 16, so those are two spellings of one id rather than two
ids. Marker names and organ systems are deliberately absent — `lipids` and
`hepatic` say what a compound affects, not what it is, which is the same line
item 1a has to hold for `risk_domains`.

**One gate is stricter here than for routes and forms, and it is the interesting
part.** `local_to_compound` fails open when a span names no other compound,
which is right for a route: "inject every other day", in a passage about this
compound, means this compound. It is wrong for a class, because the class
phrases in a passage usually belong to the *other* drugs it discusses. The test
case is one real sentence:

```text
Boldenone is an anabolic steroid, and most people run an aromatase
inhibitor with it because it does aromatize.
```

Two classes, one passage, one of them boldenone's. `aromatase inhibitor` names
no compound, so the fail-open rule would have handed it over. `drug_classes`
therefore passes `require_compound_named=True` to `validate_term`: one span has
to write the compound and the class together. A class is a definition, and a
definition names its subject. Refusals land in `metadata_rejected` like any
other, so a class that was proposed and refused stays distinguishable from one
nothing ever proposed.

**Not read from the catalog, deliberately.** `catalog/compounds.json` carries a
`category` and a `subcategory` per compound and it is tempting, since it is
tracked and reviewable. They are storefront shelves: `Ancillaries / Sleep`,
`OTC Supplements / Mushrooms`, `Peptides / Bioregulators`. A few are genuinely
pharmacological (`19-Nortestosterone Derivatives`, `DHT Derivatives`) and the
rest would publish merchandising as pharmacology. The corpus states classes in
prose and that is what is read.

**One pre-existing bug fixed on the way, and it was not small.**
`expand_queries` expanded template-major — every name for template one, then
every name for template two — and truncated at
`metadata.max_queries_per_objective` (40). With three names that spent the whole
budget on the first thirteen templates. Measured on trenbolone with three
aliases: **10 of the identity objective's 24 templates were never issued at all,
for any name**, including `{drug} oral`, `{drug} intramuscular`, `{drug}
concentration` and `{drug} route of administration`. Appending class queries to
that list would have done nothing. The expansion now issues the bare names
first, then every template for the compound itself, then the aliases with what
is left, so an objective's whole question is asked about the compound the report
is for. The cap is unchanged at 40, so retrieval cost is unchanged; what changed
is which 40.

**What this changes about existing reports.** Nothing until they are
regenerated. `drug_classes` is not part of `corpus_fingerprint` any more than
the rest of the metadata configuration is, so a bulk run still skips a current
report — which is item 7's whole argument. Every report in `drafts/rag/` keeps
`drug_classes: []` until then, and that value reads correctly in the meantime:
an empty list has always meant "this document records none".

**Documentation and tests are current with the code.** `FORMAT.md` gained §4.1
with the full id list, and `tests/test_format_doc.py` now checks that list
against the configuration so it cannot drift. `README.md`'s frontmatter example
and its **Structured metadata** section describe the field and the strict
locality rule. `agents.md` carries the invariant. `tests/test_metadata.py` has
eight unit tests for the gate and one end-to-end test that builds a report from
the sentence above and asserts that `anabolic_androgenic_steroid` reaches the
frontmatter while `aromatase_inhibitor` is refused with its reason recorded.
339 tests pass.

**Still open, and deliberately not done here.** The vocabulary will need
members: it covers what this corpus writes today and a compound whose class
nobody in the corpus states will correctly render `[]`. Add ids when a real
compound turns up needing one, not speculatively — an id in that file asserts
nothing about any compound, but a long list of classes the corpus never writes
is a list nobody can ground.

## 3. Prefer body-weight dosing rules over worked examples

**Status:** the units are supported. One extraction preference is not reliable.

`mg/kg`, `mcg/kg`, `g/kg`, `IU/kg` and the `/lb` equivalents are in `DOSE_UNITS`,
carry `basis: body_weight`, and normalize to a weekly figure that stays
per-weight (`5 mg/kg/day` → `35 mg/kg/week`). Pounds are not converted to
kilograms. Refusing to represent these was refusing to report what a source
said, which is the wrong kind of caution. Keep all of it.

**What is left.** When a passage states a rule and then works it out —

```text
1 mg/lb, therefore a 225 lb person would use 225 mg
```

— the rule is the claim and the worked numbers illustrate it. The prompt asks
for the rule; the extractor still tends to return the example, so trenbolone
records

```text
225 mg/week
```

rather than the more general source claim

```text
1 mg/lb
```

Both are things the source said, so nothing published is false, but the entry is
less general than the claim behind it and a reader at 180 pounds is shown a
figure computed for somebody else.

**Prefer a deterministic post-processing/grounding rule to more prompting.**
Look for the pattern

```text
X amount per kg/lb ... therefore at Y kg/lb that equals Z
```

and prefer the underlying per-body-weight rule. That is pattern work, which is
in keeping with the rest of this feature, and it does not compete for a model's
attention the way another prompt clause does. An explicit worked-example clause
in the schema (`derived_from_rule`) is the alternative and the weaker one.

**Never silently derive a rule the source did not state.** Dividing a stated
absolute dose by a body weight the passage happens to mention produces a
per-weight rule nobody wrote. The point is to prefer a rule that is *there*.

**Preserve every existing safety and grounding gate.** Removing the old unit ban
removed one of the three refusals keeping animal dosing out, so the remaining
two were strengthened: for a per-body-weight dose an animal term **anywhere in
the cited evidence** is disqualifying, not just one in the quoted span. Do not
relax that without restoring a third gate.

**Re-test the animal gate afterwards on a veterinary-heavy compound.**
`boldenone` is the obvious candidate, and it sits at the top of the bulk triage
ranking with 78 items, so there is plenty to test against. Do not assume the
gate generalises from a compound whose corpus is mostly human.

---

## 4. Improve compound locality where worthwhile

**Status:** routes, forms and dose amounts are all locality-checked, and the
check is narrow on purpose. Keep it. Do not redesign the matcher.

A route or a form is refused when the clause containing it names a different
compound from `catalog/compounds.json` and does not name this one. That closed
the measured failure — `injection` on a trenbolone report grounded by
"injectable testosterone", and `injectable_oil` grounded by "injection of
oil-based testosterone". Everything else fails open, because a false rejection
costs real information and a miss costs one unchecked span.

Two of the three known gaps look worth the complexity. The third does not.

### 4a. Recognise substances outside the compound catalog

The locality vocabulary is `catalog/compounds.json` — 434 compounds, and the
record this repository already builds rather than a hand-written list of words
that are not substances. A passage naming a research chemical, a brand the
catalog spells differently, or an ordinary drug outside the PED domain is not
recognised, and a route or form statement attributed to it can leak onto the
report compound.

**The fix is a second vocabulary, not a smarter matcher.** Atomic fact payloads
already carry entity labels (`entities` in `FACT_PROVENANCE`), they name
substances the catalog does not, and they are already in the index. Investigate
using those fact-level entities as a secondary substance vocabulary for the same
clause-level check. Its coverage improves as item 6 progresses, which is one
reason to re-measure this after that extraction rather than before it.

### 4b. Recover obvious transcription variants of the report compound

The dose-amount check refuses on the compound's own name when a transcript
mis-hears it. A trenbolone dose was rejected because the span read

```text
250 milligrams Trembolone per week
```

and `Trembolone` matches nothing.

**Add a conservative per-compound spelling/transcription-variant mechanism,
preferably in catalog context or aliases** — the route `--alias` and
`drafts/catalog-context/<slug>.json` already provide.

**Do not introduce general fuzzy matching between arbitrary compounds.** One
letter separates a mis-transcription from a different drug, and this pipeline
already refused to fuzzy-match ester names for the same reason
(`hexahydrobenzylcarbonate` was filed under `acetate` once). The asymmetry that
makes this safe exists only because we already know which compound the report is
being generated for: a near-spelling of *the target* is worth recovering, and a
near-spelling of anything else is not.

### Not worth doing yet

Two locality cases stay open deliberately. Do not spend significant effort on
them unless new measured failures show they matter:

- **A name shorter than six characters.** `test`, `eq` and `gh` are ordinary
  words at least as often as they are names; refusing a route because a span
  contains the word "test" would cost more than it saves. The consequence is
  that a span naming only a short alias goes unchecked.
- **A claim in a different clause.** "Oral tablets, unlike insulin injections"
  keeps its `oral`, which is right — but so does a sentence where the other
  compound genuinely owns the route and a comma happens to sit between them.

---

## 5. Make organizer fact selection reproducible

**Status:** the writer half is done. The organizer is the remaining stochastic
stage.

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
with no seed, so *which* facts it promotes varies run to run. Across three
replays of the full report the active-life figure was promoted every time and
the hexahydrobenzocarbonate half-life was promoted once; across five
frozen-evidence replays of one section the active-life figure was promoted in
three. Every detail that *was* promoted survived into the prose, so this is now
a planning variance rather than a writing one, and it is visible in
`outline.json` rather than only in the paragraph.

**Do this and only this: add an `organizer_seed`** alongside
`generation.writer_seed` in `config/pipeline.yaml`, and pass it through the
organizer model call. The immediate goal is reproducibility —

> identical evidence + identical configuration should produce the same plan

— not better plans. A seed makes a plan repeatable; it does not make it right.

**Do not, in this task,** raise `generation.claims.max_per_subsection` from 4, or
restructure the organizer prompt to walk the section objective's named
properties one at a time. Both are real options and both change what a plan
contains, which makes them impossible to evaluate against a stage that is still
varying on its own.

**Then measure with frozen-evidence replay.** `rag_pipeline.py replay <drug>
<section>` re-runs organizing, writing and the planned-detail check over a saved
`final_evidence.json` with no retrieval and no embedding, which is the only way
to tell an organizer change from retrieval drift. Compare several seeded replays
and check whether important details are now consistently promoted. Consider the
broader organizer changes only if a *reproducible* failure remains — the failure
this work opened for no longer reproduces.

---

## 6. Finish atomic fact extraction for transcripts

**Status:** 114 of 330 transcripts have facts. No wiki page or catalog record
has any, and that is the right priority: transcripts are the highest-value
source in the corpus.

**Treat this as a compute task, not a new architecture task.** The extraction
system is already resumable and cache-aware and needs no new machinery. It needs
a GPU and about half a day of not being interrupted for very long. Continue
extraction across the remaining transcript corpus rather than adding
source-ordering or source-type filtering machinery.

**Where it stands, measured on the current store.**

| | |
|---|---|
| transcript sources with facts | 114 of 330 |
| transcript chunks extracted | 4,635 of 12,453 |
| facts in `storage/facts/` | 53,968 |
| fact points in the Qdrant `atomic_facts` collection | 53,968 |
| documents in the lexical fact index | 53,968 |
| transcript chunks remaining | 7,818 |

The last run wrote all 114 caches between 15:25 and 22:01 on 2026-08-28 — 4,635
chunks in about 6 h 36 m, or roughly **5 s per chunk** on an RTX 4070 with
`qwen3.5:4b`, consistent with the ~6 s/chunk measured earlier. The remaining
7,818 transcript chunks are therefore about **11 to 13 hours**.

**The stale manifest and lexical index were diagnosed and repaired — the cause
was not the kill.** It was the manifest schema bump. `MANIFEST_VERSION` went to 4
in b2e6c41 (2026-08-27 16:57), and `load_manifest` discards a file whose version
does not match, so the next run rebuilt the manifest from nothing and wrote
`facts_indexed: false` for all 854 sources while 53,968 extracted facts sat
untouched in `storage/facts/`. From then on `facts_current` — which asked the
manifest, not the cache — was false everywhere, so no run gathered the cached
facts, and with extraction off `rebuild_facts` was false too, which left the
lexical fact index at the 1,502 documents a 15:53 run had written. Vector search
saw 53,566 facts and term matching saw 1,502 of them, and the two were fused as
though they had searched the same corpus. Nothing failed and nothing reported it.

The 402-fact gap was a second, real defect: extraction flushes the cache before
it embeds, deliberately, so that a kill during the expensive half does not throw
away model calls already paid for. One source (`dOmg5b_C3UY`) was killed in that
window and reached the store 402 of its 475 facts short.

Both are fixed. The cache is now what decides whether a source has been
extracted — it is keyed by chunk content hash, model, and prompt version, so an
entry for every chunk *is* the record — and an ordinary `ingest` rewrites the
manifest from it, re-indexes facts the store is missing, and rebuilds the
lexical index, all for no model calls. Extraction also checkpoints the manifest
every ten sources, so a killed run no longer discards its own bookkeeping, and
`status` now compares the two indexes and warns when they diverge instead of
printing both numbers and leaving the reader to notice. The repair run made no
model calls, re-embedded one source's 475 facts (439 of them embedding-cache
hits), and recovered the 402: both indexes now hold 14,797 chunks and 53,968
facts and `status` reports no warnings.

**Sequencing within the corpus: transcripts, and do not build machinery to
reorder it.** `Indexer.loaders()` runs transcripts, then catalog, then wiki, and
`--limit` caps the sources a run works on in that same order — which is now the
order we want, so nothing is needed. The previously proposed source-type
extraction filter (`ingest --facts --source-type wiki`) is dropped. Wiki (1,875
chunks) and catalog (476, including stacks) remain useful supplementary sources
at about 4 hours together and can be picked up afterwards; they are not the
priority for this workload.

**Do not reach for `corpus.index_transcripts: false` to skip past transcripts.**
That flag controls what is *indexed*, not what is extracted: with transcripts
disabled the manifest reports 330 sources as vanished and the next ingest
deletes 12,453 chunks from the store.

**What it buys.** Transcripts are the most information-dense and most nuanced
material in the corpus, and today they are available only at chunk granularity.
A fact is retrieved and judged as a unit; a chunk is not. The wiki's trenbolone
monograph makes the general case plainly — it opens with

```text
**Chemical Formula:** C20 H24 O3  **Molecular Weight of Base:** 270.3706
**Active life:** 2-3 days  **Anabolic/Androgenic ratio:** 500/500
```

followed by a page of prose about the compound's appeal and its 19-nor
derivation. As one 1,400-character chunk that is mostly background, and the
pharmacokinetics organizer duly excluded it, then recorded in its own coverage
note that no active-life figure was available. As atomic facts, `Active life:
2-3 days` stands or falls on its own. A transcript is the same problem an order
of magnitude worse: one specific figure sits inside several minutes of
conversation about something else.

This also pairs with span allocation (`retrieval.fusion_mode: span`) and would
have been close to useless before it. Under the old summed-RRF ranking a short,
specific fact matches *fewer* queries than a long chunk and so scores *lower* —
extraction would have made the material more precise and less likely to be
selected at the same time.

**How to run it.**

```powershell
python rag_pipeline.py ingest --facts             # resumable; the cache is respected
python rag_pipeline.py ingest --facts --limit 25  # bounded, to re-measure the rate
```

Progress is `Get-ChildItem storage/facts | Measure-Object` — one file per source
that has been extracted.

**Invariants that must survive any change here.** Extraction stays independent
from ordinary ingestion and opt-in: `facts.enabled` is false in
`config/pipeline.yaml` and `ingest --facts` turns it on for one run, because a
command whose job is "add these transcripts" must never be able to start a day
of GPU on its own. It stays resumable and content/cache aware: never invalidate
the cache except through `facts.prompt_version`, and bump that whenever the
extraction prompt changes. `FACT_PAYLOAD_VERSION` is the different lever — it
rebuilds records from cache with no model calls when the payload shape changes.
`--limit` caps the sources a run does *work* on, not the ones it walks past. And
interrupting must stay safe.

**Validate before committing the rest of the budget.** After a meaningful
additional transcript slice — another 50 or so sources — check that atomic facts
are actually improving retrieval and organizer behaviour: the share of evidence
items that are facts (83 of 405 on the trenbolone report at 22 sources),
`distinct_documents`, `max_items_from_one_source`, and whether `outline.json` is
promoting more specific details. Judge on breadth, not on length or on how the
report reads.

**Do not redesign retrieval because some source chunks have no facts yet.** A
mixture of chunk-level and fact-level evidence is the normal state and reports
must keep working correctly in it. `README.md`'s **Current limitations** still
describes the 22-source state; its figures need refreshing when this is done.

---

## 7. Final validation and one bulk regeneration

**Do not regenerate all reports while the metadata schema is still changing.**
Existing reports stay "current" across metadata changes on purpose:
`corpus_fingerprint` covers the four `generation.*_model` names and the whole
`retrieval` block and nothing else, so `generation.metadata_model`, everything
under `metadata:`, and `REPORT_SCHEMA_VERSION` all sit outside it and a bulk run
skips a report the schema change would alter. Keep that behaviour unless there
is a compelling reason to change it. Widening the fingerprint would invalidate
every report at once, which is exactly why it has never been widened, and
`dmm/report_frontmatter.py` reads both schema versions so nothing is broken in
the meantime.

Once every item above that affects report output or schema is complete:

1. run the full test suite (`python -m pytest tests/ -q`);
2. generate representative reports across different compound classes — an
   injectable steroid, an oral, a peptide, a non-PED pharmaceutical;
3. inspect the dossiers and the metadata grounding, including
   `metadata_rejected.json`;
4. verify that every defined risk domain was explicitly explored, from the
   per-domain coverage record rather than from the frontmatter;
5. verify that unsupported domains are omitted rather than rendered, and are not
   readable as an absence of risk;
6. verify lab-interference grounding, including the direction field;
7. verify body-weight rule extraction, including the boldenone animal-gate
   re-test;
8. verify compound locality edge cases — the non-catalog substance case, the
   `Trembolone` transcription case, and that `drug_classes` is populated and
   holds no class belonging to a co-administered drug;
9. compare several seeded organizer replays for reproducibility;
10. inspect retrieval and fact behaviour after the larger transcript fact
    extraction;
11. verify the updated `FORMAT.md` contract against the constants;
12. run the final bulk regeneration.

The expensive final command is approximately:

```powershell
python rag_pipeline.py bulk --force
```

**The current measured estimate is roughly thirteen minutes a compound across
the 138 compounds that clear the evidence floor — about thirty hours**, three
model calls per compound more than the pre-metadata run that measured 21 hours.
Item 1a adds at least one retrieval and one structured call per risk domain, so
measure a single compound end to end before starting and expect that figure to
grow; do not replace it with a guess.

`--force` is the right flag here and the deliberate escape hatch: it skips the
conflict check and writes unguarded, which is what adopting a hand-edited or
`report`-generated output requires. Reach for `--fresh` first if nothing needs
overwriting.

**The point of this ordering is to pay that cost once.** Every item above
changes what a report contains; running the regeneration before they are all
done means running it twice.

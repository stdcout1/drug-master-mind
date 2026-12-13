# TODO

An ordered execution plan, not a list of unrelated known issues. Each entry says
where it stands today, what is left, why it is worth doing, what it measured,
and the traps that are already known — so the decision to spend the time can be
made with the numbers in front of it.

**Read the order as a dependency chain.** Items 1 to 5 change what a report
contains or how reproducibly it is produced. Item 6 is compute, not
architecture. Item 7 pays the one expensive regeneration, once, after everything
above it has stopped changing the output. Doing 7 earlier means doing it twice.

**Items 1 to 8, 8a, 10 and 11 are done.** Item 6 completed on 2026-09-04 —
168,069 facts across all 854 sources — and its validation, the **evidence
graph**, and the cost figures item 7 plans against were all re-measured against
the finished corpus. Items 8 and 8a measured both optional retrieval channels
and both stay off.

**Schema 6 shipped on 2026-09-05** (items 10 and 11 together, as they were
always going to have to be): `lab_interferences` is retired and `mL`/`tbsp` are
dose units. That was item 7's stated precondition, so the regeneration is no
longer blocked by a schema decision.

**Item 6a is decided: do not migrate.** The store engine was never the
bottleneck. 93% of each `store.search()` call is qdrant-client Python overhead
rather than distance math, and batching a report's 1,335 queries into one matmul
is 421x faster *and exact* — so the exact-versus-approximate question the item
was stuck on does not arise. The lock remains a real cost, and a read-only copy
of `storage/` addresses it for 2.8 GB and no second process.

**Item 7 is done. The corpus is complete: 192 reports and 192 dossiers, one
`corpus_fingerprint` across all of them, schema 6, every `draft_sha256`
matching.** It ran on 2026-09-06/08 in two halves around a pause, 34h19m of
generation for the second, 0 failures and 0 conflicts. 219 compounds sat below
the evidence floor and 23 were excluded by category.

What is left is no longer a regeneration. It is **item 13**, cross-section fact
restatement, which the finished corpus made visible and which is open with one
fix measured and rejected; the audit follow-ups in item 12, most of which
shrank or vanished when re-measured; and one recorded non-fix (5a), now known
not to reach a reader.

**A method note, earned three times in one day.** Every audit finding that was
re-measured came back smaller than reported — instructional voice 91% to 7%, the
dose-directive claim to a single report, span reversal to none. Two of the
detectors used to check them were themselves wrong until a *positive control*
was run through them: one carried a literal backspace byte from a heredoc and
had never matched anything, and one could not detect the case its own item was
named for. **Run the known-positive case through a detector before believing its
zero.**

**Three defects in the bulk run itself were found while preparing for item 7 and
are fixed**, because each would have wasted or blinded the 83 hours:

- `bulk.debug` was `false`, justified by a comment claiming "tens of GB". The
  real figure is 19 MB per compound, about 2.6 GB over 138 — and with it off,
  five of the six `work/` measurement scripts cannot read the run's own output.
  Now `true`.
- The ledger recorded no prose-quality numbers, so item 9's "the next bulk run
  says whether that was enough" was not true of any artifact the run produced.
  `repeated_subsection_titles`, `near_duplicate_subsection_titles`,
  `title_repairs`, `transcribed_sections` and `max_verbatim_ratio` are now
  `LedgerEntry` fields.
- **`bulk --force` is not resumable, and item 7's own command was `bulk
  --force`.** `regenerate = fresh or force` (`bulk.py:442`) means a report
  written earlier in the same run no longer counts as current on restart, so a
  crash at hour 40 redoes those 40 hours. The run plan below uses `--force` only
  on the twelve compounds that need it.

**Items 1 to 5 are done and measured against the live index.** The schema is
final at version 6 and nothing above item 6 is still changing what a report
contains. They are kept in place rather than deleted because item 7 validates
each of them by name, and because the figures they measured are the ones item 7
plans against.

**A fifth live run, on clenbuterol, found the worst defect yet and it is
fixed.** Numbers written the way people say them were read a word at a time, so
"two hundred micrograms" became "2 100 micrograms" — and because every amount
check looks for a figure written directly against its unit, that span then
*grounded a claim of 100 micrograms*. "twenty five milligrams" grounded 5 mg.
Digit grouping failed the same way: "1,200 mg" grounded 200, and "a 1,000 mg
dose" grounded 0. These are false groundings, not missed ones: the verifier
confirming a dose no source stated, understating it by a factor of two to a
thousand, with a real quotation behind it. The corpus contains 2,044 grouped
numbers, and spelled-out amounts throughout the transcripts.

`work/reground_doses.py` is how the before-and-after below was taken: it replays
the grounding pass over a finished run's stored proposals, so a check can be
measured against real material without regenerating anything.

Four more came with it, all found on the same report:

| | before | after |
|---|---|---|
| clenbuterol doses | 8 (5 with a weekly figure) | 10 (6) |
| equipoise doses | 10 (8) | 11 (9) |

- `{"value": 40, "max": 60}` published both keys at once, which FORMAT.md says
  never happens; `{"value": 120, "max": 80}` published a value above its own
  maximum. Four of twenty-five reports carried the malformed shape.
- `term_in` rejected a digit before a unit, so `20mg` failed the unit check — on
  the spelling this corpus uses most, 3,304 glued against 2,222 spaced.
- The dosing shorthand went unread: ED 281, E3D 102, E3.5D 72, E2D–E7D 37. Only
  EOD was understood.
- Six `animal_terms` never marked a dosed animal here and were removed. `calves`
  is a muscle group — and calf cramps are the signature beta-agonist complaint,
  so the term refused clenbuterol's own side-effect material. `pig`, `porcine`
  and `bovine` name a source tissue, so they refused doses of the drugs made
  from it. The equipoise veterinary refusal still fires on `horse`.

**A sixth live run, on growth hormone, found a defect larger than any of them.**
A schedule's count was matched against a table of spellings, and the table was
missing the corner this corpus uses most. It held "3 times per week" and "three
times a week" but not **"three times per week"** — 526 occurrences against the 76
of the spelling that worked — and a miss fell through to the generic table, which
answers *once*. So "200 mg three times per week" published 200 mg/week behind a
quotation that says 600. "twice per day" (313), "twice per week" (211), "five
times per week" (104) and "3x/week" (35) all failed the same way. Measured across
the corpus, **about 1,538 stated schedules read as once against 226 read
correctly**, every error understating the weekly figure by the count. The count is
parsed now; an enumerated cross-product is always missing a corner.

Growth hormone was picked for this run because it is the corpus's best-covered
untouched compound (6,815 "growth hormone", 2,121 "GH", 394 "HGH") and the only
one whose doses are written in **IU** — a unit no previous run had exercised. It
was worth it: ten defects, six of them specific to that unit and to the peptide
class, and the run's first pass grounded five doses against twenty-five
rejections.

Two measurements, and they answer different questions. Replaying the *same*
stored proposals through old and new code isolates the fixes; regenerating shows
what a reader actually gets, and differs because a fresh pass samples differently.

| replay, one set of proposals | before | after |
|---|---|---|
| doses grounded | 5 (2 with a weekly figure) | 14 (6) |
| dose refusals | 14 | 5 |

| published report | first run | regenerated |
|---|---|---|
| `reported_dosing` | 5 | 11 |
| `pharmacokinetics` | 0 | 1 (`active_life` 4.5 h) |
| `drug_classes` | `[peptide]` | `[growth_hormone]` |
| rejections | 25 | 20 |
| audit | 181 checks, 0 errors | 235 checks, 0 errors, 0 warnings, 0 notes |

The regenerated report's eleven doses are exactly what the replay predicts from
its own proposals, so the published document and the current code agree. The
single PK figure is the "four and a half hours" span, readable only because of
the fraction fix; the twenty-to-thirty-minute half-life is still unpublished, but
now for the right reason — its span states a time-to-peak as well, and a span
carrying two figures determines neither.

- **Ranges and training splits are refused, not guessed.** "two to three times
  daily" (114 here) cannot be held by a single `count`, and both answers are
  wrong — *once* is outside the range, the upper bound overstates its floor. And
  "five days per week" is a training split in 53 of the 111 places it appears, so
  a count is never read off `days`. Refusing costs a weekly figure; guessing
  publishes a wrong one behind a real quotation.
- **`units` is how this corpus says IU** — "eight units per day", "six units of
  growth hormone" — and it was not a spelling of the unit at all, which cost six
  of the fourteen dose refusals. It is *also* how a lab result is written, and
  that sense is the larger one at 339 "units per liter" against roughly 74 dosing
  uses, so the concentration phrase is stripped before the unit is looked for.
  Admitting the spelling without excluding the denominator would have bought the
  fix for a missed grounding with a false one.
- **`i.u.` with its periods** was a different unit from `iu`. `normalize` keeps
  periods so a decimal survives, so a letters-and-periods run is now collapsed on
  its own; four more refusals were "2.5 i.u.'s" and its neighbours, refused for a
  unit written in every one of their spans. A hyphen binds a figure to its unit
  too ("a 36-unit Humatrope", 134 in the corpus).
- **A half is a figure.** "two and a half IUs" read as 2 and "half a milligram"
  did not read at all — the same understating false grounding as the spelled-out
  numerals, on the corpus's only fraction. It had been refused on the grounds
  that a corpus saying "half-life" everywhere would make 0.5 groundable anywhere,
  which is true of a naive rule and false of one anchored on the article: of
  3,800 "half"s, 1,293 are "half-life" and **not one** composes to a number,
  2,052 are bare prose, and 455 are the fractions. The figure is real — the
  veterinary span carrying equipoise's horse dose reads "half a milligram per one
  pound".
  The fleet audit confirms the value independently: the published methylene blue
  report carries `half_life: 6` read out of a span saying "half-life is five to
  six and a half hours", which is 5 to 6.5 — 6 is neither endpoint. The same span
  now reads `{min: 5, max: 6.5}`. That report is schema 4 and clears on the
  regeneration in item 7.
- **`PK_UNITS` had no `minute`**, so a peptide's half-life was unpublishable and
  growth hormone reached the frontmatter with an empty `pharmacokinetics` array.
  Its half-life is twenty to thirty minutes; Selank's is two. The corpus states
  28 half-lives in minutes and the catalog carries 87 peptides — a class-wide gap
  rather than one compound's.
- **The same defect ran in the opposite direction on the checking side.**
  `frequency_terms` emitted "per week" and "a week" for every count, so an
  extractor's `{count: 3, period: week}` grounded itself on a span reading "150
  mg per week" and published 450 mg/week — three times the stated figure, where
  the reading bug published a third of it. The base spellings are now emitted for
  count 1 alone. The check is soft, so an unconfirmed schedule costs the weekly
  figure rather than the dose.
- **`growth_hormone` was not a drug class.** The vocabulary had
  `growth_hormone_secretagogue` and `growth_factor` but not the hormone, so the
  compound's own class was refused as an unknown term. A vocabulary drifts most
  where a family is present only through its derivatives.

Two things this run found and did **not** change, both recorded rather than
papered over. Space-grouped thousands ("40 000 units") are read as 0 — but the
corpus holds about twenty of them, and "20 250 IU HCG insulin syringes" is
*twenty syringes of 250 IU*, so grouping on a space would invent figures more
often than it recovered them. And a brand name of the compound is treated as a
foreign substance: one dose was refused to "serostim or something", Serostim
being pharmaceutical somatropin. Brand names are not in the alias set, and
widening that is the same fight as `Climbutrol`.

**A seventh live run, on liothyronine (T3), found two more — and the second one
was invisible.**

The first is the widest-reaching defect yet by blast radius. **A digit in a
compound's name was read as a figure.** A quarter of this catalog is named with
one — 110 of 434 compounds: T3, T4, B12, MK-677, LGD-4033, BPC-157, IGF-1 — and
the extra number made a span look like it states two figures, which
`_quantity_from_spans` refuses. So "the half-life of t3 is anywhere between 10 to
22 hours" published **no half-life at all**: it read as {10-22, 3}. The same
sentence with the name written out reads correctly, which is how it was found.
Bioavailability went the same way. The whole digit run has to be excluded, not
just its first character — otherwise "b12" still yields 2 and "mk-677" still
yields 77, because the scan restarts inside the name. Names leading with a digit
("5-HTP", 21 of 174) are left alone deliberately: nothing separates them from
"5-day break" without knowing it is a name.

The second is a lesson about how these are found at all. **The thyroid panel was
missing from the marker vocabulary**, so a thyroid drug reported no markers —
and there was *no rejection to show for it*. A marker absent from the vocabulary
is never proposed, so it is never refused; the field simply comes back empty, and
an empty field is indistinguishable from "the sources say nothing". Every other
defect recorded in this file announced itself in the rejection list. This one did
not. The corpus states free T3 137 times, free T4 99, total T3 53 and total T4
37 — 326 measurements that had nowhere to go. The extractor's prompt names
markers by example and offered no thyroid marker either, so the vocabulary and
its illustration were fixed together.

There is deliberately no bare `t3`/`t4` marker: on this compound the bare name is
the drug and "25 micrograms T3" is a dose, whereas nobody takes a dose of *free*
T3, so the qualified names carry the measurement without the collision.

Regenerating exposed two more, both about throwing away more than the defect
warranted. **A span stating more amounts than the entry uses had the whole entry
refused**, when what the span fails to determine is only which amount the
*schedule* belongs to — the amount is written against the unit right there. On a
compound whose every passage enumerates 12.5, 25, 37.5 and 50 mcg in one breath,
that was ten of fifteen dose refusals. Dropping the schedule blocks the invented
weekly figure just as completely and keeps a true amount: 3 doses to 5, refusals
15 to 7. A range is still refused, because two ends picked out of a list is the
fabrication itself. And **`tsh` was published twice**, once graded and once not,
because the merge keyed on `relevance` — an annotation on a marker, not part of
which marker it is.

| | replay, one set of proposals | published, three runs |
|---|---|---|
| doses grounded | 3 → 5 | 5 → 3 → 2 |
| dose refusals | 15 → 7 | 3 → 15 → 3 |
| `pharmacokinetics` | — | 0 → 1 (`half_life` 10–22 h) |
| `monitoring` | — | 0 → `tsh`, `free_t3`, `free_t4` → `tsh`, `free_t3` |
| audit | — | 0 errors throughout |

**The published dose count moves the wrong way, and it is worth being straight
about why.** The extraction pass proposed 8 dose candidates on the first run, 18
on the second and 5 on the third; the grounding pass is deterministic, but what
it is given is not. The only prompt this work touched is the monitoring sentence
of `PHARMACOLOGY_PROMPT`, which cannot affect dosing, so the spread is sampling.
The replay column is therefore the measurement of the fixes — same proposals,
old code against new — and the published column mostly measures the sampler.
Re-rolling until the count improved would be choosing a run by its output, so
the third run stands as generated.

That variance is itself worth carrying into item 7: a bulk regeneration is one
pass per compound, and one pass is a noisy sample of what the corpus supports.

Two things the run got right and are worth recording as such. It refused a dose
of `{value: 25, min: 12.5, max: 37.5}` because 37.5 appears in none of its spans
— the extractor invented the upper bound, and the span check caught it. And it
warned rather than refused on a 28.54 mcg dose whose passage mentions animals,
which is the graded animal gate behaving as designed on an absolute dose.

**The live runs found four defects that no stub could have found**, and all four
are fixed: a dose unit carrying its own schedule (`mg/week`) lost every dose on
the compound; a PK figure read out of a span that never named the parameter
published two half-lives nobody stated; a monitoring marker named the way the
passage writes it was refused instead of resolved; and the compound's own
mis-transcribed name was being enrolled as a *foreign* substance, which is the
transcription-variant failure arriving through the other door. Each is written up
under its item with the span that produced it.

**Engineering and compute are different kinds of work and stay apart.** Items
1–5 were code, schema and tests, measured in hours of editing. Item 6 is a GPU
running unattended for a working day, measured in wall-clock time and safe to
interrupt. Item 7 is a multi-day machine run that must not start until the
schema is final — which it now is.

One scheduling constraint ties item 6 to the rest: embedded Qdrant holds an
exclusive directory lock, so an extraction run blocks `report`, `replay`,
`search` and `status` for its whole duration. Items 6 and 7, and any measurement
in 1–5 that needs retrieval, are serial with each other whatever the plan says.
That lock is a property of embedded mode rather than of Qdrant, which is part of
what item 6a is about.

---

## 1. Finish structured metadata — done

**Status:** implemented and tested. All nine fields extract and ground, the two
placeholders that were never going to be implemented are gone, and the schema is
5. Left in place because items 6 and 7 both depend on what landed here, and
because the cost figures below are the ones item 7 has to re-measure.

**What landed.** `risk_domains` and `lab_interferences` are populated.
`reported_concentrations` and `source_disagreements` are removed rather than
implemented: neither had an extractor, a grounding rule or a vocabulary, and a
permanent empty placeholder promises a consumer a value nothing is going to
supply. `UNPOPULATED_FIELDS` is now empty and stays as a constant, because that
is where the next field declared ahead of its extractor belongs.

**The schema version was bumped, which was the open decision.** Removing a key
is not what v4 promised — `FORMAT.md` §3 says the documented keys are not renamed
or repurposed across versions — so 4 is now documented as a version that carried
two keys nothing filled and 5 is the version that stopped. It cost one constant
and a table row. `normalize()` carries unrecognised keys through, so the 23 v4
reports in `drafts/rag/` keep their two dead keys and stay readable until item 7
regenerates them.

**1a. Risk domains.** Sixteen domains, closed in `RISK_DOMAINS`. `lipids` and
`glucose_metabolism` folded into `metabolic` — they were marker granularity,
which is the thing the design rejects — and `sleep`, `respiratory`,
`musculoskeletal` and `gastrointestinal` were added. `marker_categories` in
`config/metadata_objectives.yaml` still carries `lipids` and `glucose_metabolism`
and is a different vocabulary; `tests/test_format_doc.py` fails if an id turns up
in two of the three.

Each domain is a retrieval and extraction operation of its own: its own query
list under `risk_domains:` in `config/metadata_objectives.yaml`, one retrieval,
one structured call, and a concern vocabulary of its own (80 concerns across the
sixteen). Concerns are grounded through `validate_term` beside routes and forms,
at the loose locality bar rather than the strict one — a passage about this
compound saying "blood pressure went through the roof" is about this compound,
and demanding the name in the span would throw away most of what the corpus
writes. A domain is emitted only when a concern under it grounds.

Coverage is recorded per domain, which is what makes the invariant checkable:
`StructuredMetadata.domain_coverage`, the dossier's `risk_domain_coverage`, and
`debug/<drug>/metadata/risk_domain_coverage.json` each carry
`{"domain", "searched", "queries", "retrieved", "evidence_found", "emitted"}` for
all sixteen. A domain absent from the frontmatter and present in that record with
`retrieved: 41, emitted: false` was explored and found nothing, which is the
statement the field exists to be able to make.

**1b. Lab interferences.** A fourth objective, `lab_interference`, with its own
queries and its own pass. The gate that keeps it narrow is a vocabulary of
interference wording (`lab_interference_terms:`): the cited evidence has to say
something about the *measurement*, so "trenbolone raises hematocrit" is refused
however true it is and "cross-reacts with the immunoassay" is kept. `direction`
falls back to `unknown_direction` rather than being inferred, and `assay` is free
text held to the standard a supporting span is held to.

**The cost, which is item 7's problem.** The stage was three model calls per
compound and is now twenty: four objectives plus one per domain, with the same
number of retrievals. `metadata.evidence_limit` went from 180 to 900 because the
union is filled round-robin and a cap of 180 across twenty objectives left each
of them nine passages to cite out of the sixty it retrieved.
`metadata.risk_domains.enabled` turns the domain passes off in one edit.

**Measured on trenbolone against the live index.** All sixteen domains searched,
sixty passages retrieved each, thirteen emitted:

| | |
|---|---|
| domains searched | 16 of 16 |
| domains emitted | 13 |
| searched and empty | `neurologic`, `gastrointestinal`, `other` |
| concerns grounded | 35 |
| lab interferences | 1 (`estradiol`, `unknown_direction`) |

The three empty domains are the case the coverage record exists for: each was
explored over sixty passages and the corpus supported nothing, which is a
different statement from never having looked and is now readable as one.

The interference gate was exercised in both directions on the same marker: one
`estradiol` candidate was kept and another refused with "the cited evidence
describes no interference with a measurement, only an effect on the marker
itself". That is the distinction the field exists to make.

**Cost, measured rather than estimated.** The metadata stage alone was **7m45s**
per compound on this machine, and a full nine-section report **26m36s** —
against the 13 minutes item 7 was still planning with. `llm_calls` went from
roughly 48 to 67. Both figures were re-measured after item 6 completed and both
are now larger, for a reason that is not this item's doing: 14m25s and 36m00s.
See item 7, whose estimate is corrected there.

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
against the configuration so it cannot drift. `docs/ENGINEERING.md`'s frontmatter example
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

## 3. Prefer body-weight dosing rules over worked examples — done

**Status:** implemented and tested.

**What landed.** `body_weight_rule` in `dmm/generation/metadata_grounding.py`
reads a per-body-weight rule out of a verified span — a number written directly
against `mg/lb`, `mg/kg` and the rest, with ranges kept whole — and
`validate_dose` prefers it over the absolute amount the extractor recorded. So

```text
1 mg/lb, therefore a 225 lb person would use 225 mg
```

now records `1 mg/lb` rather than `225 mg/week`, and the `reported_text` beside
it becomes the wording that states the rule rather than the sentence about one
particular body weight.

Deterministic post-processing, as the plan called for, rather than another prompt
clause. The prompt does carry one paragraph about the case, but nothing depends
on the model reading it.

**Two guards, because this could go wrong in a worse way than the failure it
fixes.** `rule_explains` requires the recovered rule to account for the amount
that was recorded — either the same number with its basis dropped ("one milligram
per one pound" filed as `1 mg`) or that number multiplied by a body weight the
span itself states — so a span reading "trials used 5 mg/kg but bodybuilders take
500 mg a week" is refused rather than rewritten into the other claim. And a rule
is never derived: dividing a stated dose by a body weight the passage happens to
mention produces a per-weight figure nobody wrote, and a span with an absolute
dose and a body weight in it keeps the absolute dose.

Where no rule can be read the entry is still refused with the old reason, because
inferring the unit means choosing between `mg/lb` and `mg/kg` on the speaker's
behalf.

**The animal gate widens by itself, which is the good outcome.** An entry that
becomes per-body-weight answers to the wider scope — an animal term anywhere in
the cited evidence, not only in the span — so the recovery path cannot be used to
launder a veterinary dose. There is a test for exactly that shape.

**The human-dose gate was removed, and the animal gate now carries the rule
alone.** A dose is human unless something says otherwise. The old gate required a
word like "men" or "patients" somewhere in the evidence and it was refusing the
corpus's most characteristic dosing material:

| | with the gate | without it |
|---|---|---|
| equipoise | 0 of 12 | **12 of 12** |
| trenbolone | 13 of 16 | 16 of 16 |
| boldenone | 9 of 17 | 15 of 17 |

Every one of the nine distinct doses it cost was a human performance entry — a
cycle template, a tiered range, "start at 5mg ED". Not one was veterinary, on two
compounds that are veterinary drugs. A flat widening of the animal scope was
measured as the alternative and rejected: it refuses "I would recommend everybody
to start a little bit lower at maybe 250 to 300 milligrams per week" because the
word "animal" appears elsewhere in the same chunk. What shipped is graded by
proximity instead, and `work/dose_gate_policy.py` compares all four policies over
real proposals.

On the live re-run equipoise went from 0 grounded doses to 10, with the animal
gate still refusing one for "horse".

**The boldenone re-test is done, and the gate holds.** Run against the live
index, on the compound the plan named:

| | |
|---|---|
| doses the extractor proposed | 17 |
| doses accepted | 7 |
| refused by the animal gate | 1 (`horse, horses`) |
| refused for no evidence of a human population | 6 |
| refused as a per-weight span recorded as an absolute amount | 1 |
| accepted doses carrying an animal term in their span | **0** |

Equipoise is the veterinary horse drug, so this is the hostile case rather than a
compound whose corpus is mostly human, and nothing veterinary reached
`reported_dosing`. The last row is checked directly against `animal_terms` rather
than trusted from the gate's own accounting.

**A second defect turned up on the same path and is fixed.** Every dose on the
first live trenbolone run was refused: the extractor wrote the schedule into the
unit — `{"unit": "mg/week"}` with no `frequency` on 14 of 17 entries — and
`mg/week` is not a dose unit, so the report published `reported_dosing: []`.
`split_unit_schedule` separates it, the implied frequency goes through the same
wording check every other frequency does, and a per-body-weight unit is never
split because it is not an amount with a schedule. Dosing went from 0 entries to
9.

---

## 4. Improve compound locality where worthwhile — done

**Status:** both gaps worth doing are implemented and tested. The two cases the
plan set aside are still set aside, and the matcher was not redesigned.

**4a. Substances outside the compound catalog.** A second vocabulary rather than
a smarter matcher, as planned: `substance_entities` reads the `entities` payload
of retrieved atomic facts and hands the qualifying names to the same clause-level
check the catalog feeds.

Precision is the whole problem there, because a name in that list can only ever
*refuse* something, and the fact extractor is asked for "substances, hormones,
biomarkers, organs, or outcomes" — so half of what it labels is not a name. Four
gates: the label has to look like a name rather than a phrase (one word, or two
where the second is an ester), it must not be a word one of the existing
vocabularies already accounts for (routes, forms, classes, markers, units, PK
parameters, populations, risk concerns, interference wording), it must not be in
the `non_substance_entities:` stoplist, and two distinct sources have to have used
it — the ester promotion rule applied to the same problem.

`metadata.locality.use_fact_entities` turns it off in one edit and
`debug/<drug>/metadata/substance_vocabulary.json` records what a run actually
used.

**Measured on trenbolone, and it found a defect in itself.** The entity half
contributed 8 names to a vocabulary of 829. Three were what the feature is for —
`Mastron`, `boldenone undecanoate`, and a brand the catalog spells differently.
One, `neurotoxicity`, was an outcome that had slipped the stoplist and is now in
it. **Five were the report compound's own name mis-heard** — `Trembolone`,
`Tremblone`, `Tremblon`, `Tremblone acetate`, `tremolone` — enrolled as foreign
substances, which made the locality check refuse trenbolone's own doses. One
measured casualty: "250 milligrams of Trembolone per week" was refused with "the
quoted span attributes this amount to 'trembolone per week'".

That is fixed by excluding near-spellings of the report compound from the
vocabulary, at a wider edit budget than recovery uses — see 4b. After the fix the
same two Trembolone doses are accepted.

**4b. Transcription variants of the report compound.** `transcription_variant`
recovers a word one edit from the compound's own name, so the measured case —
"250 milligrams of Trembolone per week" refused because `Trembolone` matches
nothing — now grounds. Three gates hold it where it belongs: the name has to be
at least eight characters, one edit is the whole budget, and a word the catalog
records for some other substance is never a variant however close it sits. That
last one is what makes `Trestolone` safe rather than lucky.

The asymmetry the plan identified is the entire safety argument, and it is
expressed in the code as an opt-in flag: `names_compound(..., recover_variants=)`
is off by default, and the caller that builds the *foreign* name list does not
pass it. There is no fuzzy matching between arbitrary compounds and there must
not be.

**The edit budget is measured, not chosen.** Across the 459 distinct catalog
words of eight characters or more, **7 pairs are one edit apart** —
`metatrutide`/`retatrutide`, `testolone`/`trestolone`, `sunifiram`/`unifiram` —
and **39 pairs are two edits apart**, including `andarine`/`cardarine` and
`aniracetam`/`piracetam`. Every one of those pairs is two different drugs. At two
edits the neighbourhood is five times more crowded, so recovery stays at one edit
and the plan's caution is vindicated rather than merely respected.

**Exclusion gets the wider budget, because its failure direction is the safe
one.** Refusing to enrol a word as foreign costs a locality check that does not
run, which is the direction this check already fails towards; recovering wrongly
attributes another drug's claim to this compound. So `EXCLUSION_EDITS` is 2 and
`RECOVERY_EDITS` is 1, with the catalog guard on both — `Trestolone` is two edits
from `Trenbolone` and stays foreign because the catalog records it.

**What this corpus actually writes, and what is left open.** The measured
variants are `Trembolone` (1 edit), `Tremblone` and `tremolone` (2), and
`Tremblon` (3). The first three are handled. `Tremblon` is not: three edits on a
ten-letter word is a third of the name, and stretching the budget until one
example disappears is how the `andarine`/`cardarine` mistake gets made. It cost
nothing measurable on this run — no dose or term was refused because of it — and
the escape hatch the plan already named is `--alias Tremblon` or a
`drafts/catalog-context/<slug>.json` record.

**A third locality defect surfaced on the live run and is fixed.**
`attributed_substance` reads "150 milligrams *of* trenbolone" and only that
shape, so "750 milligrams testosterone intramuscularly weekly" — no `of` — was
published as a trenbolone dose of 750 mg/week. Every other gate passed, because
every other gate was satisfied: it is a real human dose, correctly quoted, of a
different drug. The clause carrying the amount now answers the same locality
question a route's clause has always answered, through the same function.

**Still not worth doing, unchanged.** A name shorter than six characters, and a
claim in a different clause. Both stay open deliberately.

---

## 5. Make fact selection reproducible — done

**Status:** implemented. `generation.organizer_seed` sits beside
`generation.writer_seed` in `config/pipeline.yaml`, defaults to `null`, and is
passed through the organizer's model call.

Exactly the one change the plan asked for.
`generation.claims.max_per_subsection` is still 4 and the organizer prompt is
unchanged, because both change what a plan contains and neither can be evaluated
against a stage that is still varying on its own.

**Measured, with frozen-evidence replay, and the result is unambiguous.** Six
replays of `trenbolone pharmacokinetics` over one saved `final_evidence.json` —
three seeded at `20260831`, three with the seed null — comparing plans rather
than prose (`work/seed_replay.py`):

| | seeded | unseeded |
|---|---|---|
| subsections | 4, 4, 4 | 3, 3, 4 |
| promoted details | 8, 8, 8 | 8, 9, 8 |
| subsection titles | identical | different every run |
| details common to all three runs | 8 of 8 | **1 of 23 distinct** |

One detail in twenty-three survived three unseeded replays of the same evidence.
That is a much starker figure than the three-of-five this item opened with, and
it is what "the organizer is the remaining stochastic stage" actually cost: two
runs of an identical configuration over identical evidence were planning
different reports. Seeded, the plan is byte-identical across three runs.

The seed does not make a plan *better* and was not expected to. What it buys is
that the next organizer change can be attributed, which is the precondition for
the two options this item deliberately left alone
(`generation.claims.max_per_subsection`, walking the objective's named properties
one at a time). Both are now evaluable; neither is done.

**A third stage turned out to need the same lever, and it was the worst of the
three.** Generating the sample report twice, an hour apart, with an identical
configuration over an identical corpus produced nine grounded doses and three
routes on one run and three doses and no routes on the other. Every entry in both
was grounded — this is which of the evidence a pass chose to transcribe, not a
correctness difference — but a frontmatter field that swings that far between
runs cannot be compared against itself, and a bulk run cannot be resumed into a
consistent corpus of reports.

`generation.metadata_seed` pins it, across all twenty passes. Measured the same
way as the organizer: two seeded runs of the metadata stage over the same corpus
produced byte-identical frontmatter and byte-identical domain coverage.

All three generative stages now have a seed, and all three are pinned at 7 in
`config/pipeline.yaml`:

```yaml
generation:
  writer_seed: 7
  organizer_seed: 7
  metadata_seed: 7
```

An earlier draft of this item showed all three as `null`, which was the shipped
default when the seeds were added and has not been true since. `docs/ENGINEERING.md` had
it right.

---

## 5a. Atomic facts that contradict their own passage

**Status:** confirmed, measured, unfixed — and the cheap moment to fix it has
passed. It was opened by the equipoise run and placed here because it had to be
decided before item 6 spent a day extracting more of them. Item 6 has since run
in full; see the closing note below for what that leaves.

**The defect.** From one chunk of `-b31WQQ0OBE` the extractor wrote both:

```text
Boldanone-deculinate (Equipoise) is post-injection pain free.
Post-injection pain in boldanone-deculinate (Equipoise) occurs unless the
injection is made into virgin muscle.
```

The second is what the source says. The first is the same conditional with its
condition dropped, which inverts it. The neighbouring overlapping chunk wrote the
same claim hedged — "is *reportedly* post-injection pain free" — so the extractor
is inconsistent about the hedge as well.

**Why nothing downstream catches it.** A fact is evidence. `span_in` matches
against a fact's text, `numeric_values` reads numbers out of it, locality is
judged on it. A fact that contradicts its parent chunk therefore grounds
perfectly, quotes literally and cites correctly — and it did: the equipoise
report emitted `injection_related / injection_site_pain` citing this fact
alongside two others that say the opposite.

**Scale, measured and honestly bounded.** `work/fact_contradictions.py` looks for
two facts from one chunk that make the same claim with the polarity flipped. It
finds **20 candidate pairs across 4,635 extracted chunks (0.4%)**, and on
inspection roughly half are genuine — the rest are complementary statements the
detector cannot tell apart ("Fish do not contain collagen type 2, 3, or 4" beside
"Fish only contain collagen type 1"). So the true rate is under 0.4% of chunks
and above zero. It is not a crisis and it is not nothing.

**What a fix costs, which is why it is not done here.** The remedy is a rule in
the extraction prompt — do not restate a conditional without its condition, and
keep the hedge — and `agents.md` is explicit that changing that prompt means
bumping `facts.prompt_version`, which invalidates every cached fact and
re-extracts it. That was 53,968 facts when this was written and is **168,069**
now that item 6 has run. That is days of GPU and it is not a decision to make as
a side effect of a bug hunt.

**The cheap thing that should have happened anyway, and the window has closed.**
This item existed to raise one scheduling constraint: item 6 was going to extract
7,818 more chunks, and if the prompt was going to change at all it should change
*before* that run, or the corpus ends up with two populations extracted under
different rules.

**Item 6 has now run, at `facts.prompt_version: 1`.** The corpus is one
population, extracted under the unfixed prompt, and the price of the fix is no
longer days of GPU for the tail — it is re-extracting all **168,069** facts. The
choice left is therefore binary and should be recorded as a decision rather than
left to drift: accept a contradiction rate measured under 0.4% of chunks and
above zero, or spend a full re-extraction on it. Accepting is the recommendation
— the rate is small, half the detected pairs are false positives, and the same
prompt edit can ride along with the next `prompt_version` bump made for another
reason.

**The price is higher than this item states, which strengthens the
recommendation.** `corpus_fingerprint` covers `manifest["fact_settings"]`
(`bulk.py:147`), and `facts.prompt_version` is part of that — so bumping it does
not only re-extract 168,069 facts, it **stales every report on disk at the same
time**. The bill is a full re-extraction *and* a full regeneration, not one of
them. Accepted and closed on those terms. What must not happen is this item sitting open as though the cheap
option were still available.

### 2026-09-08: the published-side question, and two bugs in the tool that measured this

**The rate above was only ever half the question.** A contradictory fact sitting
in the store is inert. One *promoted into a report* is a draft asserting a thing
and its opposite, which no grounding check can catch, because a fact is evidence
here and both halves quote and cite perfectly. That half was never measured.
Measured now, over all 192 reports, and the answer is **zero**.

`work/dropped_conditions.py` traces the pair through three narrowing states —
both halves retrieved into one report, both promoted into a subsection plan,
both promoted inside one section where a reader meets them together:

```
reaching one report's evidence : 33 pairs across 23 reports
  ... both promoted            :  8 pairs across  4 reports
  ... both within one section  :  5 pairs across  2 reports
```

All eight promoted pairs were read. **None is the defect.** `monster-pump`
supplies four of them on "when taking X", which is temporal rather than
conditional; `ketoconazole-shampoo` two on "without ingesting an anti-androgen";
`curcumin` one where "caution alongside anticoagulants due to the mild
antiplatelet effect" sits beside "curcuminoids have a mild antiplatelet effect",
which are one claim and its premise, both true. So the defect is real in the
store and does not reach a section of any published report.

**Two bugs in `work/fact_contradictions.py`, the tool the 0.4% came from.**

1. `FREE_OF` carried a literal backspace byte (0x08) where a word-boundary escape was meant, from a
   heredoc that collapsed the escape. The pattern therefore required a backspace
   after "free" and **never matched anything** — the `free of` arm had never
   fired. Repaired. The totals did not move, 51 pairs either way, so that arm
   contributes nothing even working. Every tracked source was scanned for the
   same corruption and is clean; this was the only file.
2. **It cannot detect the pair this item is named for**, which was found by
   feeding the documented example back through it as a positive control. Two
   independent reasons, neither about the corpus: it gates on symmetric token
   Jaccard >= 0.55 and the pair scores 0.46, because the conditional sentence is
   necessarily longer — the condition being dropped is itself what pushes the
   pair under the bar — and its containment rule requires the negated fact's
   words to be a subset of the other's, which "free" breaks.

So `51 pairs / 0.33% of chunks` is a lower bound from a detector that misses its
own headline case, and it should not be quoted as a rate. The replacement models
the right shape — one fact conditional, the other not, scored on **asymmetric
coverage of the shorter claim** (0.86 on the documented pair against 0.46
symmetric) — and carries the pair as a built-in `--self-test` so it cannot
silently stop detecting it again.

Its precision is poor and its recall is unknown: one true positive is all there
is to validate against. The zero above is "no confirmed instance after reading
every candidate", not "proven absent". **The decision to accept is unchanged and
better supported** — the defect does not reach a reader.


---

## 6. Finish atomic fact extraction for transcripts — done

**Status: complete.** All 854 sources carry facts — 330 transcripts, 79 wiki
pages, 445 catalog records and stack articles — and `status` reports **168,069
facts** in both the Qdrant `atomic_facts` collection and the lexical fact index,
with no divergence warning. The manifest was regenerated 2026-09-04. The
validation clause at the end of this item has been run and is answered below;
everything above it is kept as the record of how the run was planned and what it
cost.

**What the validation found, and it is not what the item predicted.**
`work/evidence_breadth.py` reads a run's own debug artifacts — no model calls,
no retrieval — so before and after is a diff of two directories. Trenbolone, the
2026-08-31 run against 39 fact-extracted transcripts, against a fresh run on the
complete corpus:

| | 39 transcripts | full corpus |
|---|---|---|
| evidence items | 405 | 405 |
| facts in the window | 137 (34%) | 122 (30%) |
| distinct documents | 286 | 319 |
| distinct sources | 85 | 60 |
| promoted details | 82 | 95 |
| ...citing a fact | 1 (1%) | 12 (13%) |
| subsection evidence refs | 127 | 184 |
| ...facts | 8 (6%) | 30 (16%) |

The fact **share** of the window fell, and it had to: the window is a fixed 45
items per section, so a four-times-larger fact corpus competes with itself for
405 slots and displaces chunks rather than adding evidence. Judging this run on
the share — the obvious reading, and the one this item's own "83 of 405" figure
invites — would call it a regression. What actually moved is what the organizer
*does* with the facts: 6% to 16% of subsection references, and 1% to 13% of
promoted details. That is this item's premise ("a fact is retrieved and judged
as a unit") reaching the artifact for the first time. One run against one run,
both stages sampling: a direction, not a coefficient.

**One result went the wrong way and is not explained.** Distinct sources fell
85 → 60 while distinct documents rose 286 → 319 — more documents, fewer sources.
Nothing in the stats block names this; `distinct_documents` and
`max_items_from_one_source` both look healthy. It appeared exactly when the fact
corpus quadrupled, which fits well-covered transcripts each supplying many
facts, but that is a hypothesis. Measure a second compound before acting on it.

**The prompt-version window closed while this ran — see item 5a.** The whole
corpus is extracted at `facts.prompt_version: 1`, so the contradiction fix that
item 5a wanted to land *before* this run now costs a re-extraction of 168,069
facts rather than of the tail.

**Treat this as a compute task, not a new architecture task.** The extraction
system is already resumable and cache-aware and needs no new machinery. It needs
a GPU and about half a day of not being interrupted for very long. Continue
extraction across the remaining transcript corpus rather than adding
source-ordering or source-type filtering machinery.

**Where it stood when this item was written** — kept because the estimate below
was made from it, and the run came in against it.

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
hits), and recovered the 402: both indexes then held 14,797 chunks and 53,968
facts with no warnings, and after the full extraction they hold 14,799 chunks
and 168,069 facts, still with none.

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
must keep working correctly in it. `docs/ENGINEERING.md`'s **Current limitations** still
describes the 22-source state; its figures need refreshing when this is done.
*(Done — the section was rewritten against the finished corpus on 2026-09-04.)*

---

## 6a. Get Qdrant out of embedded local mode, or decide not to — decided: not to

**Status: DECIDED 2026-09-05 — do not migrate. The bottleneck is not the
storage engine, and the exact-versus-approximate question does not need
answering because it does not arise.**

Two measurements settle it, both taken after the per-channel profile below:

    single-query numpy scan over the real matrix shape   33.6 ms
    measured qdrant local `store.search()` call         454.5 ms
    -> overhead that is not distance math                  93%

    all 1,335 of a report's queries in one matmul        1.54 s   (CPU, exact)
    the same work as measured today                        646 s
    -> speedup                                             421x

So the linear scaling recorded below is real but it is not the cost. The cost is
issuing 1,335 sequential single-vector queries through qdrant-client's Python
local mode, each one re-reading the same 516 MB matrix — 689 GB of memory
traffic per report to do 0.34 TFLOP of arithmetic. HNSW would fix the 7% that is
arithmetic. Batching removes the 93% that is not, **stays exact**, installs
nothing, and leaves every measurement in this file valid.

**The trap this item agonised over is therefore dissolved rather than
resolved.** Brute force is exact; batched brute force is exact and fast. There
is no ranking question to answer because there is no ranking change.

**Three corrections to what was believed before the measurement**, recorded
because each was argued confidently and each was wrong:

- *"Pure-Python BM25 is a large share of the same bucket and sinks the case."*
  It is 0.7%. Posting lists for a query's few terms are trivial beside a scan of
  168,069 dense vectors.
- *"Qdrant publishes no Windows binary, so this needs WSL2 or a Rust build."*
  False. `qdrant-x86_64-pc-windows-msvc.zip` ships on the releases page; it is
  one `.exe`. The install was never the obstacle.
- *"Batching also removes the exclusive lock."* False. Payloads are fetched from
  the store (`hybrid_retriever._hydrate` -> `VectorStore.fetch`), so Qdrant stays
  open and stays locked. Speed and concurrency are separate problems and only
  one of them is solved here.

**What the lock is worth, and the cheaper fix.** Server mode remains the only
way to end the serialisation, and that is now this item's *only* remaining
argument. But a read-only copy of `storage/` costs 2.8 GB and no infrastructure:
point `status`, `search` and any measurement harness at the copy and they stop
blocking a bulk run. Do that before installing a second process.

**Sequencing, and it is the point.** Batched retrieval touches the retrieval hot
path in a system whose whole value is provenance, and `replay` **cannot validate
it** — replay re-organises and re-writes over *saved* evidence and performs no
retrieval at all. Validation needs `work/risk_domain_window.py --json` and a diff
of the ordered `keys` arrays, which is a real measurement rather than a smoke
test. Meanwhile ~71 of the regeneration's ~115 hours are Ollama generation and
only ~34.5 are vector search, so this optimises the smaller term against a
machine that is idle overnight.

**So: run the regeneration on the current path, and do this work beside it
against the copy.** If the window diff comes back identical, it lands and every
future run is cheap. If it does not, nothing was lost.

### The spike is done, and batched retrieval is semantically identical

`work/batched_dense_spike.py`, run against a read-only copy of `storage/` while
the regeneration held the live lock — which is the read-replica trick working as
advertised. 50 real queries through the real embedder, top-10, against all
168,069 facts:

| | |
|---|---|
| shipped path, one query at a time | 50.9 s |
| batched, one matmul | **0.74 s** |
| speedup | **68.7x** |
| identical top-10 as a set | 49 / 50 |
| identical top-10 *in order* | 29 / 50 |
| mean overlap | 99.8% |

**The 21 reorderings are exact ties, not disagreements.** Measured directly: the
score gap between the two documents at every swap point is **0.000e+00** — not
small, zero — on all 22 measured cases, and the largest score difference on any
shared document is **2.383e-07**, about two float32 ulp. The two paths compute
the same cosine to the precision of the type and differ only in how they order
documents whose scores are bit-identical. One query in fifty has a different
top-10 *set*, which is the same phenomenon landing across the k boundary.

**That makes it adoptable, and it argues for going further than parity.** Rank
feeds RRF fusion (`record()` contributes `weight / (fusion_k + rank + 1)`), so a
tie ordered differently does change a document's fused score — symmetrically,
and only against a document it is tied with. The shipped path breaks those ties
by whatever order the scan happens to produce, which is not specified anywhere.
A batched implementation should sort by `(-score, doc_id)` and be **more**
reproducible than what it replaces, rather than merely as reproducible.

### The end-to-end window diff, and what it actually found

`work/risk_domain_window.py` run twice on a read-only copy of `storage/` — once
per backend, graph pinned off, while the regeneration held the live lock — and
diffed on the ordered `keys` arrays with `work/window_backend_diff.py`, because
the printed table is counts only and shows a pure reordering as identical.

| | trenbolone, 16 domains |
|---|---|
| windows identical | 11 |
| reordered, same membership | 2 |
| **membership changed** | **3** (+1 / −1 each) |

**On the stated bar that is a fail, and the first reading was that the backends
are not interchangeable.** Three documents were displaced, mid-list at positions
5, 8 and 19 rather than at the window edge, which rules out a simple truncation
effect.

**Then the swapped pairs were checked, and all three are bit-identical
vectors** — `vectors identical = True`, elementwise difference `0.000e+00`. No
document was displaced by a better or worse one; two facts indistinguishable to
any dense retriever traded places. Together with the two pure reorderings, every
difference across 16 windows is a tie, so the honest count is **16 of 16
semantically identical, with 5 windows exposing ties the shipped path resolves
arbitrarily.**

**The mechanism matters more than the verdict.** RRF weights by rank, so two
facts tied on cosine receive *different* fused scores purely from which one the
scan returned first. A tie therefore does not stay contained: it changes fused
scores and pushes a third document across the window boundary, which is why the
swaps land mid-list. **Window membership in the shipped pipeline is already
partly non-deterministic, and nothing in the code specifies it.** The
`(-score, doc_id)` sort is a fix for that pre-existing defect rather than a
compatibility risk to be justified, and the batched path is the first thing that
would make these windows reproducible run to run.

### Corrected on three compounds: the tie explanation does not generalise

The paragraph above was written from trenbolone alone and **overstated its
case**. Repeating the diff on liothyronine and growth hormone, and then checking
every differing pair across all three:

| | identical | reordered | membership changed |
|---|---|---|---|
| trenbolone | 11/16 | 2 | 3 |
| liothyronine | **15/16** | 1 | **0** |
| growth hormone | 11/16 | 2 | 3 |

**37 of 48 windows are byte-identical.** Of the 18 differing pairs examined,
**5 are bit-identical vectors and 13 are not.**

Split by kind, because the two are not comparable:

- **Membership changes: 5 of 6 are bit-identical duplicates.** Those are
  benign — two facts indistinguishable to any dense retriever trading places.
  **One is not:** growth hormone `dermatologic`, where the gained and lost
  documents differ by 2.388e-02. That one is a real change of evidence and is
  **unexplained**.
- **Reorderings: 12 pairs, none bit-identical.** These are adjacent
  transpositions of genuinely different documents — a chunk and a fact swapping
  rank, for instance. Their *fused* scores must have been close to flip, but
  "close" is not "equal", and the harness records no scores, so whether these
  are ties is **not established**. The earlier claim that every difference was a
  tie rested on trenbolone's three membership pairs and did not test the
  reorderings at all.

**So the bar is not met.** The batched path is not proven ranking-equivalent: it
changes the relative order of documents that are not identical, and on one
window it changes which evidence is present. `storage.dense_backend` stays
`qdrant`.

**What would settle it**, and it is small: `risk_domain_window.py` records
`keys` but not scores. Emitting the fused score beside each key makes the
question mechanical — a reordering whose two documents carry equal fused scores
is a tie and is safe; one whose scores differ is a behaviour change and is not.
That is the measurement to take before this is reconsidered, and it is cheaper
than any of the runs already done.

**What is not in doubt** is the speed: 68.7x on the dense channel, ~34.5 hours
of a 115-hour regeneration. The prize is real and unclaimed.

**One thing batching does *not* buy, stated because it was claimed in passing
and is false.** An exhaustive cosine comparison is O(N) in the collection either
way; batching improves the constant, not the complexity class. The matrix is
read once per batch instead of once per query, which is where the 68.7x comes
from — but a corpus twice the size still costs twice as much to scan. "Removes a
cost that scales linearly with the corpus" was wrong. Only an approximate index
changes that exponent, and the reason this repository does not want one is
recorded above.

### The root cause is fixed in the shipped path, not in the new backend

The council's decisive point, and it reframes everything above: **the
tie → rank → fused-score cascade was never a property of the batched backend.**
It is a latent defect in what fusion is fed, which swapping backends merely
exposed.

`order_hits` now sorts every channel's results by `(-score, doc_id)` and
renumbers `rank` before fusion sees them — dense and lexical alike, since BM25
scores tie too. So the arbitrary choice becomes a specified one, identical for
every backend.

**This makes the shipped path reproducible, which it was not.** The pipeline
never guaranteed that the same corpus and the same queries produce the same
windows twice; it only looked that way because one scan order happens to be
deterministic. Every retrieval measurement recorded in this file was stable
rather than reproducible, and the difference had not been noticed.

**`storage.dense_backend` is now part of `corpus_fingerprint`.** Where the
vectors live does not change a report; how a tied document is ranked does.
Without it a corpus generated half on each backend would be indistinguishable —
neither the ledger nor the frontmatter records the backend — and "the next
regeneration" would never trigger on its own. That was the one option the
council rejected outright: adopting later, quietly, on a corpus that could not
report which half was which.

### Resolved: 48/48, and it took two fixes to the shipped path

Three rounds of measurement, and **two of the three diagnoses were wrong**. The
sequence is worth keeping because the wrong ones looked convincing:

| | windows identical | shared docs with a different fused score |
|---|---|---|
| no fix | 37/48 | 3.90% |
| `order_hits` (exact tie-break) | 45/48 | 1.45% |
| + quantise to 1e-6 | 45/48 | 1.45% — **no effect at all** |
| + `OVERFETCH` past the cut | **48/48** | **0.00%** |
| quantisation then removed | **48/48** | **0.00%** |

1. *"Every difference is a tie."* Written from trenbolone alone; refuted by two
   more compounds.
2. *"The residual is float noise below exact equality."* A batched matmul does
   disagree with a per-query scan by ~2e-7, so quantising the comparison looked
   right. It changed **nothing** — the same 25 documents drifted, exactly.
3. *"Truncation happens inside the backend."* Correct. Ask for `top_k` and the
   store returns *its own* `top_k`, so documents tied at the k-th position come
   back as different **sets** rather than a different order, and no sort applied
   afterwards can recover a document that was never handed over. Measured at
   top_k=10: 2 of 60 queries returned a different set; fetching 10 past the cut
   and truncating after the deterministic sort took that to 0 of 60.

**Both fixes are to the shipped path, not to the batched backend.** Channel
order and the top-k boundary were arbitrary in the qdrant path too — stably
arbitrary, which is why nobody noticed. The pipeline now guarantees that the
same corpus and the same queries produce the same windows twice, which it did
not before.

**The quantisation was removed, and the removal was verified rather than
assumed.** Its earlier no-op finding was taken before `OVERFETCH` existed and
the two plausibly interact — without quantisation two documents whose true
scores differ by ~2e-7 can order differently, because each backend computes
slightly different values. So the A/B was re-run with it gone: still 48/48,
still zero drift, and the windows are byte-identical to the run that had it —
1,728 documents, 0 differences. It really did nothing.

Worth keeping as a note on method rather than just deleting: the change was
tested, committed, and shipped on the strength of a diagnosis that later proved
wrong. It cost nothing because it was inert, but a fix that had *worked* on a
wrong theory would have been much harder to notice.

### The speedup, re-measured on the live store rather than the replica

**14.2x, not the 68.7x the spike suggested**, and the gap is instructive: the
spike put 50 queries through one matmul, while `_dense_hits` calls the index one
query at a time. So what ships removes qdrant-client's per-call overhead — 93%
of a `store.search()` — and leaves the batching itself unclaimed.

| channel | qdrant | matrix | |
|---|---|---|---|
| `fact_dense` | 242.69s | 17.40s | 13.9x |
| `chunk_dense` | 24.25s | 1.54s | 15.8x |
| lexical, entity | ~2.2s | ~2.3s | 1.0x |
| **wall, 534 queries** | **311.0s** | **21.9s** | **14.2x** |

The `embedding` row is excluded deliberately: it reads 2670x, which is the
embedding cache being warm on the second run rather than anything the backend
did. Excluding it the honest figure is 270s → 22s, **12.3x**.

Even so the prize is **larger** than the 34.5 hours estimated, because it takes
nearly all of retrieval rather than a share of it: **778s → 55s per report**, so
a report goes 36 min → 24 min and the 192-compound run goes **115h → ~77h**.

`MatrixDenseIndex.search_batch` exists and is tested. Wiring the retrieve loop
to it would claim the rest, and is worth roughly 40s of a 24-minute report —
recorded as headroom, not scheduled.

**Confirmed on the live pipeline, and the triage phase is the cleanest reading
available.** Triage is pure retrieval with no model calls, so the whole speedup
lands on it: **0.6–1.0 compounds/min on the qdrant backend against 15.0/min on
the matrix backend**, taking the 411-compound pass from about 6h24m to roughly
28 minutes. That is the 14.2x arriving intact on real work rather than in a
harness.

### Where the regeneration stands

Started 2026-09-05 on the matrix backend, cancelled during generation at the
user's request to be resumed later. Triage completed in ~28 minutes and one
compound was generated before the stop: **methylene-blue, 6,266 words in 1,665s
(27.75 min)** — close to the 24-minute projection, and the first end-to-end
timing of a report on this backend.

That report is archived at `drafts/archive/2026-09-05-partial-run2/` rather than
left in place. `SCORE_EPSILON` was never part of `corpus_fingerprint`, so a
resumed run would have read it as current and skipped it, leaving one report in
the corpus produced by code the other 191 were not. Twenty-eight minutes of
regeneration is cheaper than that inconsistency.

**Its ledger row is the first real answer to item 9, and it is not the expected
one:** `title_repairs: 0` beside `repeated_subsection_titles: 2` and
`near_duplicate_subsection_titles: 3`. Investigated from the debug artifacts
rather than guessed at, and it separates into three things.

**The guard is wired correctly.** `llm_calls_by_role` records
`organizer_title_repair: 1`, so it fired once — on `takeaways`, where 4 of its 5
titles collided with earlier sections — and the retry was discarded for not
being strictly better. That is the accept-only-if-better rule behaving as
designed. Firing there is also right rather than officious: the takeaways
objective says in as many words *"Do not repeat detail already given in earlier
sections"*. The model was asked twice and did not comply.

**It had a real blind spot, and it is fixed.** The guard compared a section's
titles only against `already_covered`, because the measurement it was built on
said all 51 exact repeats then on disk were cross-section and none was within a
section. `overview` broke that on the first report generated after it shipped:
21 subsections, two of them titled "Reason for Use: Fat Loss via Beta-2
Adrenergic Receptors". `_colliding_titles` now also compares each title against
the ones the same section has already used, and the retry warning names both
cases. A premise measured over one corpus did not survive the next report.

**And it surfaced something larger than titles.** `overview` returned **21
subsections, fourteen of them prefixed "Reason for Use:"**, against a prompt
that says two to six is typical. Repeated titles were only the symptom that made
it visible. Investigated below, and it did not end where it looked like it was
going.

### The overview outline, investigated

**What is established.**

- **Isolated to one section.** Every other section of the same report came back
  at 3 to 5 subsections. Only `overview` was 21.
- **Slicing, not volume.** The same compound generated before this work carried
  **4** overview subsections and 6,130 words; the new run carried **20** and
  6,266. The word count barely moved, so the same material was cut five times
  finer.
- **Degenerate by shape, not just by count.** Eight of the 21 subsections cite a
  single evidence item each, and five are `Reason for Use: Fat Loss via
  <mechanism>` — one heading per leftover passage. The head of the outline is
  healthy: the first six carry 10, 2, 9, 5, 4 and 7 items.
- **Not historically normal.** Across the 32 reports archived before this run,
  `Overview` averages 4.6 subsections with a maximum of 9.

**What is refuted.** The obvious explanation was that a fact-dense window
atomises into one subsection per fact. It does not hold: `overview` is **40%
facts**, one of the *lower* shares in the report, while `adverse_effects` is 64%
facts and produced five subsections.

**What breaks the story, and is unresolved.** `work/seed_replay.py` re-runs the
organizer over the section's **saved** evidence with no retrieval and no
embedding, which isolates the organizer from everything else. Replayed at seed 7
— the seed that produced the 21 — and at two others, it returns **five or six
well-formed subsections every time**, identical across runs at a given seed:

```text
Identity, Classification, and Availability
Medical Origins and Approved Indications
Mechanism of Action and Physiological Effects
Forms, Administration Routes, and Bioavailability
Reasons for Use in Performance and Physique Contexts
```

**So the 21-subsection outline is not reproducible from its own evidence at the
seed that produced it.** That is the finding, and it is a bigger one than the
bloat: item 5 records that `generation.organizer_seed` makes a plan
byte-identical across replays, and it does — three runs at one seed agree
exactly. What it evidently does *not* do is make a live run and a replay of that
run agree. Something outside the saved evidence and the seed differs between the
two paths, and until that is named, "the organizer is reproducible" is true only
of replays compared with each other.

Candidates, none tested: the prompt is not byte-identical between the two paths
(hydration budget, evidence formatting, or the `already_covered` block), or the
live outline hit `organizer_num_predict: 2000` mid-enumeration and what landed
in the artifact is a truncated response rather than a considered one. The second
would explain the shape neatly — a model that starts listing and is cut off
looks exactly like this.

**A caution for whoever picks this up: `replay` overwrites
`debug/<slug>/<section>/outline.json`.** The live 21-subsection artifact is gone,
destroyed by the replay that investigated it. The published Markdown survives in
`drafts/archive/2026-09-05-partial-run2/` and still shows its 20 headings, but
the outline itself is not recoverable. Copy the artifact before replaying it.

**Not fixed, and deliberately not guarded against.** A cap on subsection count
would hide this rather than explain it, and the last two guards in this file were
both built on premises that did not survive the next report. The next step is to
reproduce a live overview run — not a replay — and diff its organizer prompt
against the replayed one.

### Why there are so many ties: the corpus has duplicate facts

Measured over the whole fact collection: **8,593 redundant copies in 7,940
duplicate groups, with 16,533 facts (9.8%) sitting in a group** — 159,476
distinct vectors behind 168,069 facts, so about **5.1% of the corpus is an exact
repeat**. Mostly pairs (7,471 groups of two), with a long tail up to one group
of ten. The 400-character chunk overlap is the obvious cause: the same statement
falls in two adjacent chunks and is extracted twice.

**Nothing downstream is broken by this, which was worth checking rather than
assuming.** `_deduplicate` keys on normalised *text* rather than on `doc_id`, so
identical facts collapse even though their ids differ, and it runs *before* the
pool is truncated (`hybrid_retriever.py:550`) — so duplicates neither reach a
writer nor consume window slots. The duplication is real in the store and
handled everywhere it would matter.

**What is still owed before this ships.** The window diff is one compound. It
should be repeated on a second — liothyronine or growth hormone, whose baselines
predate the fact ingest — to confirm the pattern is not trenbolone-specific.
Beyond that, this measured the fact collection's dense channel in isolation. A real implementation has to keep `_hydrate`'s
payload fetch working, leave the chunk collection and the lexical channels
untouched, and be validated end to end on `work/risk_domain_window.py --json` —
ordered `keys` arrays, not the printed table. And the `dense_backend` switch does
not go under `retrieval:`, which is inside `corpus_fingerprint`.

**One trap for whoever implements it.** A `dense_backend` switch must NOT go
under the `retrieval:` block — that block is inside `corpus_fingerprint`
(`bulk.py:139-160`) and touching it stales every report on disk. And if a store
change ever *is* made, mode and exactness belong in the fingerprint first:
"`storage.qdrant` is not in `corpus_fingerprint`" is a hole, not a benefit,
because a ranking shift would leave pre- and post-migration reports
indistinguishable.

---

**The measurement that opened this, kept because the reasoning above depends on
it.** The premise held and the prize was larger than this item claimed — but not
for the reason it gave.

The original 13-hour figure came from a subtraction nothing had checked, and the
first pass at re-scoping this item guessed that pure-Python BM25 was eating a
large share of the same bucket. Both are now settled by measurement:
**85.9% of retrieval time is dense vector search, BM25 is 0.7%, and the prize is
~34.5 hours of a ~115-hour regeneration.** What remains genuinely open is the
speedup a server would deliver and whether it can be had without changing
ranking.

**The 5m44s is a subtraction, not a measurement.** The only timer in this
codebase records *model* time (`LocalLLM._record`, `wall_seconds`). There is no
retrieval timer and no embedding timer. The 5m44s comes from a stopwatched
14m25s minus a measured 8m41s of model time — and the 14m25s appears in no
artifact on disk.

A better figure is already available and needs no stopwatch:
`drafts/rag/source-dossiers/trenbolone.json` gives `wall_seconds` 2159.7 against
1335.9s summed over `llm_seconds_by_role`, so **823.8s per report is non-model
time**, 38% of the wall clock. That is the real quantity worth attacking.

**"Non-model" is not automatically "Qdrant", and that objection has now been
tested and dismissed.** The same bucket also holds two BM25 searches per query
— `dmm/retrieval/bm25.py` is a pure-Python posting-list loop (`bm25.py:100-102`)
over a 168,069-document index — plus the entity channel's `documents_containing`
lookups over that same index, and none of that would move under a store
migration. It looked like a serious confound. **Measured, it is 0.7% of
retrieval time.** See the profile below: posting lists for a query's handful of
terms are tiny next to a brute-force scan of 168,069 dense vectors, so the
pure-Python loop costs about 4 ms per query against the fact scan's 455 ms.
The objection was reasonable and it was wrong.

**"Step 1 is an eight-minute probe" is also not right**, on three counts. There
is no Docker runtime, no Qdrant binary and no compose file on this machine.
`work/metadata_probe.py` emits no timing at all, so it cannot answer the
question unmodified. And step 1 strictly *contains* step 2 — you cannot time
server-mode retrieval without a populated server collection, and building one is
the migration. Realistically it is hours, dominated by installing a container
runtime and re-indexing 183k points.

**One trap that has to be decided before any probe, not after.** Local mode is
exact brute-force search; a server above the 20,000-point `indexing_threshold`
answers approximately via HNSW by default, and `store.py:146` passes no
`search_params`. So step 1 (want it faster) and step 3 (require identical
windows) may be mutually exclusive unless `exact=True` is forced — in which case
much of the speedup is what you just gave up. Note also that
`risk_domain_window.py`'s *printed table* is counts only and would show a pure
reordering as identical; only the `--json` `keys` array detects it.

**One thing the item got right, and it is worth keeping:** `storage.qdrant` is
**not** part of `corpus_fingerprint` (`bulk.py:139-160`), so flipping the mode
stales no report. That also means a migration that silently changed ranking
would invalidate every measurement in this file without anything noticing —
which is what makes the `--json` check mandatory rather than advisable.

### Retrieval now has a directly measured rate, for free

The 2026-09-05 `bulk --probe-only` run is a retrieval benchmark nobody set out
to take: **zero model calls**, 411 compounds at 99 seed queries each — about
**40,700 queries** — against the live index, in **6h22m**.

    22,933 s / 40,689 queries = 0.564 s per query

That is the first *measured* retrieval cost in this repository, and it makes the
subtraction that opened this item checkable. One report issues 567 metadata
queries plus 768 section queries:

| | |
|---|---|
| 1,335 queries × 0.564 s | **752 s** |
| dossier `wall_seconds` − Σ `llm_seconds_by_role` | **823.8 s** |

Two independent routes to within 9% of each other, so **roughly 91% of a
report's non-model time really is retrieval**, and the remaining ~70 s is
fusion, selection, hydration and process overhead. The item's instinct was right
even though its arithmetic was not: at 192 compounds this is about **40 hours of
the 115-hour regeneration spent in retrieval**, which is a much larger prize
than the 13 hours originally claimed.

### The channel split, measured — and it says the store is the whole story

`work/retrieval_profile.py` on trenbolone, 19 objectives, 534 queries, 311 s,
no model calls (`work/retrieval-profile-tren.json`):

| channel | seconds | share |
|---|---|---|
| **`fact_dense`** | **242.7** | **78.1%** |
| `embedding` | 41.4 | 13.3% |
| `chunk_dense` | 24.3 | 7.8% |
| `fact_lexical` | 1.5 | 0.5% |
| `chunk_lexical` | 0.7 | 0.2% |
| entity, hydration | 0.13 | ~0% |

**85.9% of retrieval is dense vector search, and 78% is the fact collection
alone.** The BM25 objection above accounts for 0.7%.

**The scaling is the proof, not the share.** `fact_dense` costs 454.5 ms per
call over 168,069 points; `chunk_dense` costs 45.4 ms over 14,804. That is
**10.01× the time for 11.35× the points** — linear in collection size, which is
what an exhaustive scan looks like and what an HNSW index exists to replace.
Local mode is doing exactly the work the 20,000-point warning describes.

This run also re-derives the rate independently: 534 queries in 311 s is
**0.582 s/query** against the probe's 0.564 s/query, measured on a different
workload the same day.

**So the prize is real and it is bigger than the item claimed.** 86% of ~752 s
of per-report retrieval is ~646 s of vector search, and over 192 compounds that
is **~34.5 hours of the ~115-hour regeneration** — against the 13 hours this
item originally estimated. The 13 hours were wrong twice over: understated in
size, and arrived at by a subtraction that happened to land near the right
answer for the wrong reason.

**None of which settles the migration**, because the speedup is still unmeasured
and the exact-versus-approximate trap below is unresolved. What it settles is
that the question is worth the container: the time is where the item said it
was, in the store, and the alternative explanation has been eliminated.

One incidental observation from the same run, worth recording because it is
evidence about the store rather than about the pipeline: the probe was
**CPU-saturated across multiple cores with essentially no disk reads** — 8 GB
resident, the whole collection deserialised into memory at client open. That is
embedded local mode doing exact brute-force search over 168,069 points, which is
precisely the work an HNSW index exists to avoid.

### The replacement first step, which is genuinely cheap

`work/retrieval_profile.py` runs the real metadata retrieval plan through the
real retriever, reads per-channel timers off it, and makes no model calls and no
migration. `HybridRetriever` now accumulates `channel_seconds` and
`channel_calls` per channel — chunk/fact dense, chunk/fact lexical, entity,
graph, hype, embedding, hydration.

```powershell
python work/retrieval_profile.py Trenbolone --alias Tren --alias Parabolan `
  --json work/retrieval-profile-tren.json
```

It needs the Qdrant directory lock and takes about five minutes. **Run on
trenbolone 2026-09-05**; the result is below and in
`work/retrieval-profile-tren.json`.

**The decision rule was written before the numbers existed, and the numbers
answered it.** The rule was: if the dense channels dominate, the premise holds
and a server migration is worth pricing properly; if BM25 and entity are
comparable or larger, the cheapest hour is an indexing change and this item
should say so. **The dense channels are 85.9%.** The premise holds.

What is still owed before anything is installed is the exact-versus-approximate
decision above — a server over 20,000 points answers approximately by default,
`store.py:146` passes no `search_params`, and requiring identical windows may
give back much of the speedup. That is a design question, not a measurement, and
it should be settled before a container is installed rather than after.

**What has not changed:** the exclusive directory lock is real, it does serialise
every command in this file, and that remains a genuine argument for server mode
independent of any speedup. It is just not worth 13 hours of anybody's estimate
until the profile says where the time goes.

### The original framing, kept for the record

**The measurement that opened it.** After extraction the metadata stage is
14m25s per compound, of which model time is 8m41s (`metadata` 299.6s,
`metadata_risk_domain` 221.8s). The remaining **~5m44s is retrieval and
embedding**, against a fact collection that went from 39,652 to 168,069 points.
Every run prints the store's own warning about it:

```text
Local mode is not recommended for collections with more than 20,000 points.
Collection <atomic_facts> contains 168069 points.
```

The bench numbers say the same thing from the other side: the narrowed
risk-domain window cut prompt characters by 31% and made the stage *slower* end
to end on both liothyronine and growth hormone, because prefill is no longer
what the stage spends its time on. Item 8 took the prompt-side saving already;
there is no second one to take.

**What it is worth.** ~5m44s per compound over the 138 of item 7 is about
**13 hours** of the ~83-hour estimate, and that is only the metadata stage —
the nine section retrievals pay the same tax and are not separately measured
yet. A second, non-time benefit is structural: the exclusive directory lock that
serialises every item in this file is a property of embedded mode. In server
mode `report`, `search`, `status` and an extraction run stop blocking each
other, and the bulk run stops being a thing that must own the machine.

**What is already true, so this is smaller than it sounds.** `storage.qdrant`
already carries `mode: local | server` and a `url`, and `open_client` in
`dmm/retrieval/store.py` is a two-branch function that honours it. Nothing in
the pipeline is written against embedded mode. This is a container, a config
line, and a migration — not a code change.

**What is genuinely unknown, in the order it should be answered.**

1. **The speedup, measured rather than assumed.** `work/metadata_probe.py` runs
   the metadata stage alone in about eight minutes and is exactly the right
   probe: same compound, same seed, local against server. If the retrieval share
   does not fall substantially, stop here — the rest of this item is not worth
   doing for its own sake.
2. **The migration, and what it costs.** The local-mode on-disk format is the
   client's, not the server's, so the collections are rebuilt rather than
   copied. Item 6 established that this needs **no model calls**: the fact cache
   is what decides whether a source was extracted, and an ordinary `ingest`
   re-indexes from it. Embeddings are the real question — the repair run
   re-embedded 475 facts with 439 embedding-cache hits, so the cache covers most
   of the corpus, but "most" over 168,069 facts is not nothing and should be
   counted before the run rather than discovered during it.
3. **Whether retrieval is identical afterwards.** This is the trap. A migration
   that quietly changes ranking would invalidate every measurement in this file
   and be attributed to whatever ships next. `work/risk_domain_window.py` is the
   check that already exists: run it on trenbolone before and after and require
   the same windows, not merely similar ones. The `pytest` suite passing is not
   evidence here — it runs against fixtures, not this corpus.
4. **Payload indexes, which local mode silently ignores.** The test run prints
   `Payload indexes have no effect in the local Qdrant`, so any filtering the
   code asks for is being done the slow way today. Whether that matters is worth
   knowing once the client is one that honours it.

**What would make this not worth doing.** A server is a second process to run,
back up and keep alive, against a pipeline whose whole design premise is that it
runs locally with no hosted dependency — `docs/ENGINEERING.md` says so in its first
paragraphs. If step 1 shows a small gain, the honest outcome is to record the
number here and keep embedded mode, and item 7 pays 83 hours once. That is a
legitimate result and this item should not be treated as a foregone conclusion.

**Sequencing.** Do step 1 before the item 7 regeneration, because 13-plus hours
is worth an eight-minute probe. Do not do steps 2 to 4 *during* the regeneration
— a store migration and a 138-compound run must not be in flight together.

---

## 7. Final validation and one bulk regeneration — done 2026-09-08

**Status: complete.** 192 reports, 192 dossiers, every pair present, 0
`draft_sha256` mismatches, one `corpus_fingerprint` (`12d084e29e30aa00e22b`) and
`schema_version: 6` across all of them — the pause between the two halves did
not split the corpus. Ledger: 411 rows, 192 `written` and 219 `skipped_thin`,
nothing else. The log carries no traceback across 34h19m.

The PED.md guard shipped *between* the halves, which turned the run into its own
controlled experiment: `audience_leak_repair` fired on 13 of the 139 reports
written after it and 0 of the 53 before, and the longest verbatim run from
PED.md fell from 45 words to 13. Five pre-guard reports were regenerated
afterwards (`dhb` 45→16, `berberine` 18→6, `anavar` 15→5, `dihexa` 15→7,
`anastrozole` 12→4). `dhb` remains over the 12-word limit: the guard fired once
and kept a genuine improvement, which is accept-only-if-better working, not
failing.

Two things the finished corpus revealed that no earlier run could: item 13, and
the fact that `replay` does not reproduce a shipped section even at a fixed
`organizer_seed` — the harness every prompt comparison is measured with.

**Do not regenerate all reports while the metadata schema is still changing.**
Existing reports stay "current" across metadata changes on purpose:
`corpus_fingerprint` covers the manifest's `settings` and `fact_settings`, every
source hash, the four `generation.*_model` names, the whole `retrieval` block
and `storage.dense_backend` — and nothing else, so `generation.metadata_model`, everything
under `metadata:`, and `REPORT_SCHEMA_VERSION` all sit outside it and a bulk run
skips a report the schema change would alter. Keep that behaviour unless there
is a compelling reason to change it. Widening the fingerprint would invalidate
every report at once, which is exactly why it has never been widened, and
`dmm/report_frontmatter.py` reads both schema versions so nothing is broken in
the meantime.

**Several of these steps are now done, on trenbolone and boldenone, and are
recorded under their own items.** What follows is still the checklist for the
bulk run, but steps 4 to 9 have each been exercised once on a real compound
rather than only on stubs — see the measured tables in items 1, 3, 4 and 5. What
none of them has been exercised on is *breadth*: two compounds is not 138, and
the failures that remain are the ones a second compound class shows.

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

**A bulk run re-triages from scratch, and on an unchanged corpus that is pure
waste.** `run()` calls `self.probe(target)` for all 411 candidates before it
generates anything, and there is no way to hand it a probe it already has. On
the 2026-09-05 corpus that is **6h22m of retrieval before the first report is
written** — repeating, query for query, a `--probe-only` run finished an hour
earlier whose answers are sitting in `drafts/rag/bulk-probe.json` under the same
`corpus_fingerprint`.

Worth a `bulk --use-probe <path>` that loads a probe report and skips triage when
its fingerprint matches the current one, refusing when it does not. It is about
5% of a full run and rather more of a re-run. Not done before the 2026-09-05
regeneration deliberately: a new branch in the bulk runner immediately before a
115-hour job trades machine time nobody is short of for risk in the one place
that cannot be re-run cheaply.

**The run plan, and it is deliberately not one command.** `bulk --force` is
**not resumable**: `regenerate = fresh or force` (`bulk.py:442`) and `_action_for`
only honours `skipped_current` when `not regenerate` (`:419`), so a report
written at hour 3 of a `--force` run is regenerated again after a crash at hour
40. Over an 83-hour desktop run that is a real hazard, and "the ledger is current
and a rerun resumes" — true of plain `bulk` — is false of this flag.

So `--force` is used only where it is actually needed: the seven compounds whose
outputs conflict with the ledger, plus the five that are "current" but were
generated before the transcription repair and the organizer title work landed.
All twelve have to be regenerated regardless, so this costs nothing extra and
buys a twelve-compound pilot.

**What was actually done on 2026-09-05, and it is simpler than the plan below.**
Everything in `drafts/rag/` was archived to
`drafts/archive/2026-09-05-pre-item7/` and then cleared, which makes
`output_state` return `absent` for every compound (`bulk.py`: `if not any(exists)`).
So a single plain `bulk` regenerates all 192 — including the seven conflicts and
the five pre-mitigation "current" reports — while staying **resumable**, which
`--force` is not. Backing up and clearing is strictly better than forcing: same
coverage, same one command, and a crash at hour 40 costs one compound rather
than forty hours.

The pilot-then-main plan below is kept as the shape to use when there is
something on disk worth preserving in place.

```powershell
# 1. Pilot, ~7 h. The only place --force belongs.
python rag_pipeline.py bulk --force `
  --slug trenbolone --slug clenbuterol --slug equipoise --slug hgh `
  --slug liothyronine-t3 --slug tudca --slug green-tea-extract `
  --slug masteron --slug omega-3-fish-oil --slug clomiphene-citrate `
  --slug metformin --slug bpc-157

# 2. Read the pilot before committing the rest.
#    title_repairs / repeated_subsection_titles / near_duplicate_subsection_titles
#    are in the ledger now, so this is one file rather than twelve dossiers.

# 3. Main pass. Crash-resumable; skips the twelve above.
python rag_pipeline.py bulk
```

**N has been re-measured, and it is 192, not 138.** `bulk --probe-only` was
re-run on 2026-09-05 against the finished fact corpus. The August artifact is
preserved at `work/premeasure-baseline/bulk-probe-2026-08-27.json`; the new one
is `drafts/rag/bulk-probe.json` at fingerprint `c75e0f40`.

| floor (`min_items`) | 2026-08-27 | 2026-09-05 |
|---|---|---|
| 8 | 158 | 195 |
| **10 (shipped)** | **138** | **192** |
| 12 | 129 | 187 |
| 15 | 110 | 171 |
| 20 | 86 | 143 |

**54 compounds newly clear the floor**, and which ones is the tell: `selank`,
`mots-c`, `pt-141-bremelanotide`, `gonadorelin`, `cardarine-gw501516`,
`propranolol`, `telmisartan-40mg`, `ketoconazole-shampoo`. Peptides, SARMs and
ordinary pharmaceuticals — the classes that were thin before item 6, and are
thin no longer because the fact extraction that completed on 2026-09-04 gave
them retrievable material that names them. This is item 6 paying out somewhere
nobody was looking for it.

**The floor curve has also gone flat at the bottom, which is new.** 8 → 10 now
costs 3 compounds where it cost 20 in August, so lowering the floor buys almost
nothing. Raising it is where the choice now is: 12 costs 5 compounds, and even
**20 leaves 143 — more than the 138 this plan was written around**. If the
budget below needs cutting, the floor is the honest lever, and the evidence for
raising it is stronger than it has ever been.

**Which makes the budget 115 hours, not 83.** 192 × 36m00s = **115.2 h**, before
the title guard's addition above. That is a 39% increase and it is not a
re-estimate — it is the same per-compound figure against a corrected N.

**Re-measured after items 1 to 5 landed, on this machine, against the live
index.** The old figure of roughly thirteen minutes a compound is stale and the
new one is not a guess:

| | before | after items 1–5 | after item 6 |
|---|---|---|---|
| metadata stage alone | ~1 min (3 calls) | 7m45s (20 calls) | **14m25s** (31 calls) |
| full nine-section report | ~13 min | 26m36s | **36m00s** |
| `llm_calls` per compound | ~48 | 67 | **77** |
| 138 compounds | ~30 h | ~61 h | **~83 h** |

**The title guard adds to this, and the pilot is what prices it.** An organizer
call averages ~42s (379.2s over 9 sections on the trenbolone dossier), and the
guard spends one extra call per *colliding* section. On the reports as they
stand that is roughly four collisions each if both the exact and near checks
fire, so up to ~3 minutes a compound and **~6-7 hours over 138** — a real
addition to the figure below, not a rounding error. It could also be far less:
the guard only fires where the prompt mitigation already failed, and nobody has
measured how often that is on current output. The pilot's summed `title_repairs`
is the number that settles it, which is why it is in the ledger.

**Eighty-three hours is the number to plan the bulk run against**, and the third
column is not more model work — it is the fact collection. Of the 14m25s
metadata stage, model time is 8m41s (`metadata` 299.6s, `metadata_risk_domain`
221.8s), leaving about **5m44s of retrieval and embedding** per compound against
a collection that went from 39,652 to 168,069 points. Embedded Qdrant prints a
warning above 20,000 points on every single run and this is what it is warning
about.

That reorders the levers, though not in the direction this paragraph first
claimed. The prompt-side saving has already been taken (item 8) and is worth
nothing in wall time. Dense vector search is 85.9% of retrieval and ~34.5 hours
of this run — but item 6a has since established that the cost is Python
per-query overhead rather than the store engine, so **the cheapest hour is a
batched dense read path, not a deployment change**, and it is exact.

**None of that blocks this run.** ~71 of these ~115 hours are Ollama generation;
vector search is 34.5, on a machine that is idle overnight. The batching work
happens beside the regeneration against a read-only copy of `storage/`, not
before it. Do not run a store migration during the regeneration, and do not
delay the regeneration for an optimisation worth a third of it.

Two levers below, both already in the configuration and both a real trade rather
than a free saving:

- `metadata.risk_domains.enabled: false` removes 16 retrievals and 16 calls per
  compound and takes the report back to roughly the old cost. It also renders
  `risk_domains: []` for every compound, which reads as "this document records
  none" — accurate, and the whole point of item 1a discarded.
- Generating the risk domains for a subset — the compounds with the deepest
  coverage — and the rest without is possible but leaves two populations of
  report that look identical and are not. If that is done, it has to be legible
  from the dossier, and `risk_domain_coverage` already is: a report generated
  with the domains off carries no coverage record at all, which is exactly the
  "never explored" state the record exists to distinguish.

Measure one compound again before committing the budget if anything above
changes; the two probes in `work/` are how these figures were taken
(`work/metadata_probe.py` runs the metadata stage alone, without the
twenty-six minutes of prose that is noise when the metadata stage is what
changed).

`--force` is the right flag here and the deliberate escape hatch: it skips the
conflict check and writes unguarded, which is what adopting a hand-edited or
`report`-generated output requires. Reach for `--fresh` first if nothing needs
overwriting.

**The point of this ordering is to pay that cost once.** Every item above
changes what a report contains; running the regeneration before they are all
done means running it twice.

## 8. Risk-domain retrieval cost — the window narrowing, benched and costed

The sixteen risk-domain passes were the largest single block of prefill in a
report: 45 evidence items and a 12 KB hydration budget each, sixteen times per
compound, for answers that are a handful of concerns. On the measured trenbolone
run each domain grounded between zero and five items out of the 45 it was shown.

**What shipped.** A domain pass now reads 36 items with a 6,000-character
hydration budget, against 45 and 12,000 for the four recall-critical objectives.
The numbers came from `work/risk_domain_window.py`, which re-runs retrieval with
no model calls and asks whether the passages the previous run's domains actually
cited are still inside the window:

| window | hydration | prompt characters | cited passages retained |
|---|---|---|---|
| 45 | 12000 | 699,662 | 37 of 37 |
| 45 | 6000 | 591,029 | 37 of 37 |
| **36** | **6000** | **485,837** | **36 of 37** |
| 30 | 6000 | 421,630 | 32 of 37 |
| 24 | 6000 | 355,003 | 29 of 37 |

24 was the first guess and it is the wrong one: the last 18% of prompt costs a
fifth of the grounded evidence. This narrows the window, never the search —
`retrieval_limit` still returns 60 candidates per domain.

With the model in the loop (`work/risk_domain_bench.py`, one process, seed
pinned) the trenbolone metadata stage went from **496.9s to 434.1s**, of which
the risk-domain calls went from 212.0s to 185.9s, while emitting the same 13
domains, the same 47 grounded items, 38 concerns against 36, and 60 rejections
against 61. Treat the concern count as unchanged rather than improved: a
different window changes the prompt and so the whole sampling path, and this
stage is a sampler.

**What was built and is off.** Two recall channels were added to put good
passages inside the narrower cut, and neither earned its place on this corpus:

- **The evidence graph** (`dmm/retrieval/evidence_graph.py`, `rag_pipeline.py
  graph`) links facts to risk domains through the concern spellings already in
  `config/metadata_objectives.yaml`. Trenbolone retained 36 of 37 cited passages
  without it and 35 with it; clenbuterol and liothyronine were unchanged; it
  rescued nothing.
- **HyPE** (`dmm/ingestion/hype.py`, `rag_pipeline.py hype`) writes the questions
  a fact answers and indexes them as a second representation of it. With
  questions generated for 99 facts, switching the channel on took retained cited
  passages from 36 to **28** — a partial question index is not a neutral channel,
  because it can only lift the facts that happen to have questions.

**Both were called corpus problems rather than design problems.** Only 8,475 of
39,652 indexed facts carried any risk-domain wording, and not one trenbolone fact
was linked to `cardiovascular`, because the fact corpus covered the wiki and
catalog fully but just 39 of 330 transcripts — item 6.

**Item 6 is done, and the graph was retested on one compound.** The graph now
links **37,743 of 168,069** facts through 41,677 domain links, so the corpus
excuse is spent, and on trenbolone it injected 27 candidates across 11 of 16
domains to rescue one cited passage and displace another — net retention 33
either way. `metadata.risk_domains.graph.enabled` stays `false`.

That was one compound, against the three the original finding used. It has since
been run on the other three: 48 candidates across four compounds bought one
rescue and two displacements, and clenbuterol went backwards. **The full
four-compound table is in item 8a**, which closes the graph half; HyPE is
measured there too, on three compounds, and also stays off.

**Read the retention numbers with the harness's own control in front of them.**
`retained_in_baseline` asks whether today's *45-item baseline* still holds the
passages the baseline run cited, and it holds **41 of 108** — up from the 37 of
108 recorded above, but nowhere near all of them. So "33 of 108 retained" is not
a 75-passage loss to the narrowing; it is 33 of the 41 still reachable at all,
80%. The corpus has moved under this comparison twice now, and the shipped
36/6000 setting has never been validated against a stable baseline.

**What is still unmeasured.** The retention figures compare against what an
earlier run cited, and that run has drifted: today's 45-item baseline itself
recovers only 37 of the 108 passages the August trenbolone run cited. The
comparison supports one setting against another on today's corpus, which is the
question being asked, and it does not support any claim about absolute recall.
`work/risk_domain_bench.py` is the other half — it runs the stage twice for real
and diffs emitted domains and concerns.

**It has now been run on the second and third compound class, and the result is
that one run a side cannot answer the question.** Liothyronine (oral thyroid
pharmaceutical) and growth hormone (peptide, dosed in IU) against the trenbolone
run already recorded:

| | tren | liothyronine | growth hormone |
|---|---|---|---|
| domains emitted, 45 → 36 | 13 → 13 | **3 → 2** | **5 → 7** |
| concerns, 45 → 36 | 38 → 36 | 4 → 3 | 10 → 17 |
| grounded items | 47 → 47 | 17 → 16 | 37 → 39 |
| stage seconds | 496.9 → 434.1 | **763.0 → 824.3** | **790.0 → 821.8** |

The narrowed window lost `cardiovascular` and its `cardiac_remodeling` concern
on liothyronine and gained `dermatologic` and `endocrine` with seven more
concerns on growth hormone. Moving in both directions across three compounds is
the signature of the sampler, not of the window — which is what the item's own
caution predicted — so the bench confirms nothing and refutes nothing at one run
a side. Deciding the window on it would need several runs per side per compound,
which is a GPU day for a setting whose remaining benefit is prompt size.

**The saving this item shipped has evaporated, and that is the finding.** The
narrowed side was *slower in wall time on both new compounds*, while its
risk-domain model time fell 72.2s → 54.3s on liothyronine and was identical
(104.6s) on growth hormone. The 496.9 → 434.1 gain measured on trenbolone was
taken when model time dominated the stage; after item 6 it does not. The metadata
stage is now 14m25s of which 5m44s is retrieval against a 168,069-point
local-mode collection (item 7). The honest claim for 36/6000 is **31% fewer
prompt characters** — 671,898 → 465,207, re-measured on the full corpus — and no
longer a wall-clock saving. Keep the setting; stop describing it as speed.

## 8a. Both retrieval channels, now measured

Both optional channels are off, and neither was off for a reason that had been
measured to the standard this file applies elsewhere. Both now are: the graph on
four compounds, HyPE on three. They stay off, and the two sections below record
what that rests on.

### The graph, measured on four compounds

The *index* covers everything: 37,743 of 168,069 facts linked through 41,677
domain links, rebuilt after item 6 and confirmed by `status`. The *measurement*
does not. It is one compound:

| trenbolone, `--graph-candidates 40` | |
|---|---|
| candidates the graph injected | 27, across 11 of 16 domains |
| cited passages rescued | 1 (hepatic, 8 → 9) |
| cited passages displaced | 1 (renal, 2 → 1) |
| net retention, with vs without | 33 = 33 |

**That is narrower than the finding it replaced**, which covered trenbolone,
clenbuterol and liothyronine. It is also narrower than the standard this item
applies to HyPE below, and than the benches in item 8, which moved in both
directions across three compounds. The direction is probably right — 27
candidates spent to rescue one passage and lose another is not a near miss — but
one compound is not the answer, and it was written up as though it were.

**The measurement, which needs no GPU.** Retrieval only, no model calls, roughly
7–15 minutes each. Serial: embedded Qdrant holds an exclusive directory lock.

```powershell
python work/risk_domain_window.py Clenbuterol --graph-candidates 40 `
  --alias Clen --alias Clembuterol --alias "Clenbuterol Hydrochloride" `
  --json work/window-clen-graph40.json

python work/risk_domain_window.py Liothyronine --graph-candidates 40 `
  --alias T3 --alias Cytomel --alias Triiodothyronine `
  --json work/window-lio-graph40.json

python work/risk_domain_window.py "Growth Hormone" --graph-candidates 40 `
  --alias HGH --alias GH --alias Somatropin --alias "Human Growth Hormone" `
  --json work/window-hgh-graph40.json
```

The alias lists are the ones the real runs used (`work/clen-report-v3.log`,
`work/t3-report-v3.log`, `work/hgh-report-v3.log`), not invented: alias breadth
feeds query expansion, so a different list measures different retrieval. Each
compound's citation baseline is its own `debug/<slug>/metadata` — clenbuterol
2026-08-31, liothyronine and growth hormone 2026-09-01, all predating the fact
ingest, which is the situation the trenbolone measurement was taken in.

**Read the control before the result.** `retained_in_baseline` says how much of
that compound's cited set today's 45-item baseline still holds. Where it is low
the absolute retention says little, because the corpus moved under it — but the
with-graph against without-graph difference stays valid, since both sides are
measured today on one index. That difference is the whole question.

**The decision rule, written before the numbers exist.** The graph earns
reconsideration if `retained > retained_without_graph` on any compound with no
displacement elsewhere. Net zero across all three confirms the closure on the
spread the original finding used, and this item closes. Anything in between is
mixed, and it stays open rather than being read to taste.

**`graph.enabled` does not move on a result.** Even a positive finding earns a
deliberate decision, not a config edit buried in a measurement commit. Nothing
currently argues for turning it on; what is in doubt is only how firmly it can
be said to be worthless.

**The three runs are done, and the rule closes the item.** Procedure as written
above, re-run serially in one session on the current index (`work/run-graph40.sh`,
tallied by `work/graph40_summary.py`), each compound's own aliases, each against
its own pre-ingest `debug/<slug>/metadata` baseline:

| `--graph-candidates 40` | tren | clen | lio | hgh |
|---|---|---|---|---|
| candidates injected | 27 | 5 | 5 | 11 |
| domains touched, of 16 | 11 | 5 | 4 | 7 |
| cited passages | 108 | 14 | 7 | 27 |
| *control:* still in the 45-item baseline | 41 | 6 | 6 | 21 |
| retained without the graph | 33 | **6** | 5 | 21 |
| retained with the graph | 33 | **5** | 5 | 21 |
| rescued / displaced | 1 / 1 | 0 / 1 | 0 / 0 | 0 / 0 |

**Read the control first, once.** Today's 45-item baseline holds only 6 of 14 of
clenbuterol's cited set and 41 of 108 of trenbolone's, so neither absolute
retention means much — the corpus moved under both. Liothyronine (6 of 7) and
growth hormone (21 of 27) are intact. None of that touches the with-against-without
difference, which is measured today on one index in one process, and is the
question.

**48 candidates across four compounds bought one rescue and two displacements.**
No compound satisfied `retained > retained_without_graph`. Clenbuterol went
backwards: `musculoskeletal` 3 → 2, one cited passage displaced for one injected
candidate that rescued nothing.

**The literal rule and this result, stated rather than smoothed.** The closing
branch reads *net zero across all three*; clenbuterol is **−1**, not zero. A
negative sits on the closure side of zero rather than between zero and positive,
so it confirms the closure instead of leaving the item mixed — but the next
reader will redo this arithmetic, so it is written down rather than rounded.

**Why it is null, which the retention counts alone do not say.** The graph fired
on every compound — it co-tagged 67, 18, 1 and 24 of the window slots — but
across all four compounds **not one window item arrived on the graph channel
alone** (`only_graph` is empty everywhere; `channels` is a plain `list[str]`, so
the comparison is real and not a type artifact). Every fact the graph named was
already being found by the dense, lexical or entity channels. The graph is
therefore not adding reach to a 36-item window; it is adding fusion weight to
passages that were already in it, and that reweighting is exactly what displaced
a cited passage on clenbuterol and on trenbolone.

**Item 8a's graph half is closed.** `metadata.risk_domains.graph.enabled` stays
`false`, unchanged by this measurement per the paragraph above. The honest claim
is now stronger than "unmeasured": on the spread the original finding used, plus
growth hormone, the graph channel costs more cited passages than it saves. HyPE
below is still owed.

### HyPE: the test that was owed, and how to run it

**State, counted rather than estimated.** The default scope is the domain-linked
facts, which the graph rebuild took from 8,475 to **37,743**. `storage/hype/`
holds **1,959 questions covering 491 facts** across 471 sources — **1.3% of the
eligible population**, not the 5% an earlier draft of this item claimed by
reading the question count as a fact count.

**The corpus-wide run is not the only way to test this, and treating it as one
was the mistake.** A partial index is not a neutral channel because it can only
lift the facts that happen to have questions, so it favours whichever slice was
generated first — that is why enabling it at 99 facts took retained cited
passages from 36 to 28. But `rag_pipeline.py hype` has `--naming`, and
restricting generation to one compound makes the index **complete over the
population that compound's retrieval draws from**, which is the only population
a measurement on that compound reads. The objection does not apply to a scoped
measurement. The flag's own comment in `rag_pipeline.py` says as much:

> Narrow to the facts naming particular compounds. What makes it possible to
> generate for one compound, measure the channel on it, and only then decide
> whether the corpus-wide job is worth paying for -- which is the order this
> feature has to be judged in.

**Sizes, from `EvidenceGraph.domain_fact_ids()` intersected with
`_facts_naming()`**, against the code's own printed estimate of 1.5 s per call:

| | domain-linked and naming it | generation |
|---|---|---|
| trenbolone | 859 | ~21 min |
| liothyronine | 713 | ~18 min |
| growth hormone | 1,006 | ~25 min |
| whole eligible population | 37,743 (37,252 uncached) | **~15.5 h** |

**The procedure.** The evidence graph must be current first — both `--naming`
and `domain_relevant` resolve through it.

```powershell
python rag_pipeline.py graph                     # if status says it has drifted
python rag_pipeline.py hype --naming Trenbolone  # 859 facts, ~21 min, resumable
python work/risk_domain_window.py trenbolone --hype-top-k 10 --json work/window-tren-hype.json
```

`--hype-top-k` turns the channel on for the measurement without touching
`hype.enabled`, so nothing about the live configuration changes to run this.

**Take both sides fresh; do not difference against the recorded file.**
`work/window-tren-graph40.json` records 33 of 108 cited passages retained and
465,207 prompt characters, and it *cannot be reproduced from this tree*. The
harness derives its cited set from `debug/<slug>/metadata`, that measurement ran
against the 2026-08-31 artifacts, and the 2026-09-04 report rerun replaced them
— 101 distinct cited passages then against 123 now. Differencing a new run
against that file would compare two different denominators and read as a change
in the channel. Run the harness twice in the current state instead, once with
`--hype-top-k 0` and once with 10. The 8/31 artifacts are preserved at
`work/premeasure-baseline/trenbolone-debug` if the original pair is ever needed.

**What the result has to clear.** Report it exactly as the graph retest above is
reported — candidates injected, cited passages rescued, cited passages
displaced, net retention with against without. The channel earns its place only
if retention *rises* and no cited passage is displaced. Unchanged retention while
injecting candidates into a 36-item window is precisely the graph's result, and
it means there what it would mean here.

**One compound is not an answer.** The benches recorded below moved in both
directions across three compounds. Liothyronine is the second run and should be
done before any conclusion is drawn; growth hormone is the third if the first
two disagree.

**The trap.** Generating for one compound and then flipping `hype.enabled` would
reintroduce the partial-index defect for all 137 other compounds — every one of
them would be ranked against a question index that covers a rival. The bounded
run is a **measurement, not a rollout**. `hype.enabled` flips only once the whole
eligible population is covered, which is the ~15.5 h job above, and that is the
decision this test exists to inform.

The commands for the corpus-wide run, for when that decision is made:

```powershell
python rag_pipeline.py hype                    # the whole eligible population
python work/risk_domain_window.py trenbolone --hype-top-k 10
```

HyPE must not be enabled until generation covers the whole eligible population.
The gate is `hype.enabled`, deliberately not "the collection exists", because a
resumable generator leaves a partial index most of the time.

### HyPE is now tested on three compounds, and it clears the bar on none

**Procedure correction, before the numbers.** The command written above is not
sufficient, and the next person will hit this. `HybridRetriever` gates the graph
channel on `retrieval.graph_top_k > 0` alone (`hybrid_retriever.py:406`) — it
never reads `metadata.risk_domains.graph.enabled`, which only the production
extractor consults (`metadata_extractor.py:925`). The harness hardcodes
`use_graph=True` for its narrowed window, and config ships `graph_top_k: 40`, so
`risk_domain_window.py --hype-top-k 10` measures HyPE **on top of a graph-on
window** — neither the shipped configuration nor, per the item above, a neutral
one. Both sides here were run with `--graph-candidates 0`, which pins the graph
off and makes `retained == retained_without_graph` a free self-check. Scripts:
`work/run-hype-{tren,lio,hgh}.sh`, diffed by `work/hype_summary.py`.

**Coverage was complete over each compound's naming population**, which is what
this test was for: 859 trenbolone, 725 liothyronine, 927 growth hormone
domain-linked facts, generated per compound and measured before the next was
generated. One gap to note: the growth-hormone `--naming` list omitted the bare
alias `GH` that the harness passed as `--alias`, so its coverage is complete over
the naming population and slightly short of the alias population. More coverage
means more of the effect below, so this does not flatter the channel.

| `--hype-top-k` 0 → 10 | tren | lio | hgh |
|---|---|---|---|
| cited passages | 127 | 7 | 27 |
| *control:* still in the 45-item baseline | 126 | 6 | 21 |
| retained, channel off | 126 | 5 | 21 |
| retained, channel on | 92 | 5 | 23 |
| rescued / displaced | 0 / 34 | 1 / 1 | 3 / 1 |
| window items changed | 206 | 141 | 168 |
| reached the window on HyPE alone | 47 | 40 | 56 |

**Read trenbolone's −34 as churn, not as harm.** Its 2026-09-04 artifacts were
produced by *this* configuration — graph off, HyPE off, 36-item window — on the
current corpus, so the cited set is a subset of the off-side window by
construction and the 126/127 control is self-referential rather than reassuring.
Against a baseline that is itself the off side, any channel that changes 206 of
576 slots (36%) displaces a comparable share of cited passages (34 of 127, 27%).
That number says HyPE makes a very different window; it does not by itself say a
worse one. **Liothyronine and growth hormone are the independent readings** —
their baselines are 2026-09-01, predating the fact ingest — and they are net 0
and net +2. The channel is not measurably destructive on an independent baseline.

**It still clears the bar on none of them.** The rule this item set was retention
*rises* and no cited passage is displaced. Trenbolone fails on both counts,
liothyronine is unchanged while displacing one, and growth hormone rises by two
while displacing one. Three compounds, no clean result.

**The transferable finding is representational, and it holds on all three.**
The channel resolves every question hit back to its parent *fact* and records it
as `kind="fact"` (`hybrid_retriever.py:385-388`). HyPE indexes facts and only
facts; chunks have no question representation at all. So it can only ever add
fact candidates, and in a fused window with a fixed item budget that means
evicting chunks:

| | tren | lio | hgh |
|---|---|---|---|
| chunk share of the window, off → on | 66.5% → 38.4% | 60.4% → 43.4% | 79.9% → 58.7% |
| what it rescued | — | 1 fact | 3 facts |
| what it displaced | 31 chunks, 3 facts | 1 chunk | 1 chunk |

Every passage HyPE rescued across all three compounds was a fact (4 of 4) and
almost every one it displaced was a chunk (33 of 36). The chunk share falls on
every compound. That is one effect, measured three times, and it does not depend
on whose baseline is trustworthy.

**Which is also why this harness cannot finish the argument.** Retention scores a
window by how much it resembles the window a previous run cited from, and the
compounds cite chunks about 70% of the time. A channel that systematically swaps
chunks for facts is therefore penalised by the metric for the exact thing it
does, whether or not the facts it substitutes are better evidence. Settling that
needs the domain passes re-run and their output compared — `work/risk_domain_bench.py`,
several runs a side, the GPU day item 8 already priced. **What is measured here
is the swap; what is not measured is whether the swap costs the reader anything.**

**The coverage excuse is spent, though — that much is settled.** The 36 → 28
result was written down as a partial-index defect curable by generation, and it
is not: at complete coverage the fact flood is stronger, not weaker. Whatever
HyPE is worth, more generation will not change its sign.

**Item 8a closes on the terms it set.** `hype.enabled` stays `false` and did not
move for this measurement — `--hype-top-k` only, per the trap above. The ~15.5 h
corpus-wide run is not worth paying for, because coverage is no longer the
variable in doubt. Reopening this is a design change rather than a generation
job, and there are two cheaper knobs to try before the big one:

- **Weighting.** HyPE records at the default `is_real_query=True`, so its hits
  enter fusion as real query matches and compete for the per-query slots the
  `span` allocation hands out. The graph and entity channels both pass
  `is_real_query=False` deliberately (`hybrid_retriever.py:397-412`). HyPE is
  the only optional channel entering at full weight, which is a decision nobody
  made on purpose, and `hype_top_k: 10` against `dense_top_k: 12` is a large
  share of the candidate pool for a second representation of one corpus half.
- **What gets indexed.** Questions over chunks as well as facts would remove the
  structural tilt rather than counterweight it.

**The generated questions are kept.** `storage/hype/` went from 1,959 questions
over 491 facts to **11,290 over about 2,827** — the 759, 698 and 879 uncached
facts these three runs generated for, on top of what was there. The cache is
keyed by model and prompt version, so none of it is re-paid if the channel is
ever revisited.

## 9. Two report-quality defects found by reading five fresh reports, and what is left of them

Generating masteron, omega-3-fish-oil, clomiphene-citrate, metformin and bpc-157
in one bulk process turned up two defects that had been on disk for months, plus
one gap that is a schema decision rather than a bug.

**Fixed: the writer sometimes transcribes its evidence.** Measured as the
fraction of twelve-word runs in the finished prose that also appear in the
evidence block. Median over the 56 sections with debug artifacts is 0.01;
`masteron/interactions` was 0.81 and published transcript filler, a
mis-transcribed drug name and four paragraphs ending mid-word on a copied clip
marker, all at a normal word count. `generation.transcription` now measures every
section and rewrites the ones over 0.30 or carrying a clip marker, as role
`transcription_repair`. `tests/test_transcription.py` pins the threshold, the
retry, the discard rule and the off switch.

**Repeated subsection titles: prompt mitigation, then a deterministic guard.**
Re-measured over all 32 reports on disk: **51 exactly repeated `###` titles
across 20 reports**, halotestin repeating one six times, plus **85
near-duplicate pairs across 28** that the exact count cannot see. The organizer's
"already covered" block was made one line per title with an explicit
near-duplicate instruction, and the honest reading of that was "it probably is
not enough".

**The diagnosis that settled it: all 51 exact repeats are cross-section, and
none is within a section.** So the collision is entirely against
`already_covered` — which `organize()` already receives — and checking it needs
nothing the organizer is not already handed. By the ninth section that block is
forty lines long and competing with everything else in the prompt, which is
exactly the shape of failure a prompt cannot be trusted to fix on its own.

**The guard ships**, in the same shape as the transcription repair in
`section_writer`: measure after the organizer returns, retry once with the
colliding titles named, and **keep the retry only if the collisions strictly
decrease**. It costs one extra call only on a section that actually collides,
under its own `organizer_title_repair` role so the cost is visible in
`llm_seconds_by_role`. `generation.subsection_titles.repair` turns it off;
`near_duplicate_jaccard` (0.6, the threshold the 85 was measured at) tunes it.

It was built **before** the pilot rather than after, because a guard added later
means regenerating the pilot's reports a second time for a consistent corpus.

Three numbers now reach the ledger so the next bulk run answers this rather than
inviting another round of counting by hand: `repeated_subsection_titles`,
`near_duplicate_subsection_titles`, and `title_repairs` — the last being how
often the guard fired *and* its retry was kept. Zero repairs beside a non-zero
repeat count means the guard never ran; non-zero beside one means it ran and
what is left is what it could not fix. `Outline.colliding_titles` records the
latter per section.

**Not fixed, needs a schema decision: liquid dose units.** An omega-3 dosing
entry of `{"unit": "tbsp", "value": 1}` and another of `{"unit": "mL", "value":
5}` were both rejected as `no amount with a supported unit`. `DOSE_UNITS` is a
closed twelve-member enum of mass, IU and per-kilogram units, and FORMAT.md tells
consumers they may switch on it exhaustively — so adding a volumetric unit is a
contract change with a schema bump behind it, not a vocabulary edit. It affects
every liquid-form compound, which is most of the OTC supplement category. Decide
before the bulk regeneration in item 7, because that is what fixes the reports.

**Confirmed correct, do not "fix":** `routes: []` on the omega-3 report. The two
cited passages say the product is "taken with meals" and never name a route, so
grounding refused `oral` correctly. Adding "with meals" to the `oral` spellings
would be inference, which is the thing the whole grounding layer exists to
prevent. FORMAT.md already says `[]` never means "the compound does not have
this".

**Also verified clean:** none of the corpus's promotional material reaches the
prose. The omega-3 evidence includes a brand endorsement and "it's linked down
below in case you want to give that a try"; no report body carries any of it.

## 12. What three audits of the first 36 regenerated reports found

Three independent read-only audits of the 2026-09-06 run at 36 of 192 —
grounding and provenance, prose safety, and schema conformance. The headline is
that **the contract layer is sound and the prose layer is where the defects
are**, which is the opposite of where this file has spent most of its effort.

### What held, measured rather than assumed

| | |
|---|---|
| `draft_sha256` matches the report bytes | 36/36 |
| dangling `evidence_refs` | 0 |
| `reported_dosing` shape violations | 0 of 444 |
| closed-vocabulary violations | 0 |
| numeric claims in prose traceable to that section's own evidence | **1,252 of 1,252** |
| transcript `source_sha256` re-hashed from disk | 25/25 |
| all 16 risk domains searched | 36/36 |

The numbers check is the one worth trusting most: a negative control scoring the
same figures against a *different* section's evidence rejects 7.7%, so it
discriminates rather than passing everything.

**The volume dose units shipped in schema 6 work.** 11 entries across
cerebrolysin, omega-3 and albuterol, **none carrying `normalized`** — including
four where a frequency was present and the weekly arithmetic was available and
deliberately declined, which is the branch that actually matters.
`without_container_volumes` held: no vial size and no concentration leaked
through. One representational gap found: 13 cerebrolysin refusals are genuine
`mL/kg` spans, and a volumetric per-body-weight dose has no representation at
all.

### Fixed here: PED.md was being copied into the prose

`PED.md` reaches the planner, coverage checker, organizer and writer as audience
context and is never chunked, embedded or indexed. `tests/test_pipeline.py`
enforces that and `agents.md` says it "cannot ground a claim by construction".
It cannot. **What nothing stopped was the writer reproducing it**, and nothing
could see that it had: `transcription_ratio` measures the body against the
*evidence block*, and PED.md is not in it. Copied text is therefore ungrounded
by construction and invisible to every existing check.

Measured over the 36 reports, as the longest run of words shared with the
document:

| report | contiguous words |
|---|---|
| **dhb** | **45** — whole paragraphs |
| berberine | 18 |
| anavar | 15 |
| anastrozole | 12 |
| six others | 8–10, ordinary shared phrasing |

`audience_overlap` measures it and the writer retries once with the failure
named, under role `audience_leak_repair`, keeping the retry only if the overlap
strictly falls — the same accept-only-if-better rule the transcription repair
uses. `generation.audience_overlap.max_words` is 12, which sits clear of the
8–10 a phrase like "blood pressure, lipids, glucose handling" costs any document
on this subject, and is the same window `transcription_ratio` already treats as
not a coincidence. `max_audience_overlap_words` is in the stats block.

A run length rather than a ratio, because that is the shape of the failure: a
section does not drift towards PED.md, it lifts a passage or it does not.

### Not fixed, recorded

**The drug-class gate checks co-occurrence, not predication.** Three verified
leaks in 36 reports, each from a span that names the compound and the class
without predicating one of the other:

- `clenbuterol` → `anabolic_androgenic_steroid`, from *"classified under the S1
  anabolic agent, **similar to** anabolic androgenic steroids"* — a simile. A
  consumer filtering that class now gets clenbuterol.
- `melatonin` → `peptide`, `bioregulator`, from a blend *"combining melatonin
  **with two peptide bioregulators (DSIP and Epitalon)**"* — the classes belong
  to the other two ingredients.
- `glutathione` → `amino_acid`, from *"one of the three amino acids **forming**
  glutathione"* — the class of a constituent.

`FORMAT.md` §4.1 promises a co-administered drug's class is refused, and the
same guard *does* refuse `cerebrolysin → peptide` and `omega-3 → fatty_acid`.
The fix is the shape of item 4's `attributed_substance`: require the span to
predicate the class of the compound, not merely mention both.

**A 1000x unit error reached five sections of one report.** `dhb` states *"a
1-1.5% conversion rate would yield approximately three to nine **grams** of DHB
per week"*; 1–1.5% of 300–600 mg is 3–9 **milligrams**. Traced to the corpus:
the transcript says it, so the pipeline reproduced a source error exactly as the
evidence rules require. But nothing anywhere does an arithmetic sanity check,
and the report restates it as its own derived arithmetic, which adds authority
the source did not have.

**Conflicting sources are presented as complementary.** `albuterol` puts "8-16
mg per day" and "20-120 mcg daily" in consecutive sentences — a 100–800x
discrepancy, both correctly grounded with their own `reported_text`.
`FORMAT.md` says repeated PK parameters are shown as disagreeing sources; the
prose merges them instead.

**Instructional voice.** 32 of 35 reports carry an unquoted second-person
directive and roughly 15 carry a numeric dose directive, concentrated in
`Practical Takeaways` — which has the *lowest* second-person density, so this is
the writer composing prescriptive text rather than copying it. Two different
defects with two different fixes, and no copying guard touches the second.

> **Re-measured over all 192 on 2026-09-08, and the audit substantially
> overstated it.** `work/instructional_voice.py`, quoted material excluded
> because a source may be quoted saying "you": **29 of 192** reports carry a
> flagged sentence, 41 sentences in total, and all 41 were read. **About 15 are
> genuine, across roughly 13 reports — 7%, not 91%.** The rest are second person
> as explanatory register ("the muscle you're going to train", "because your
> hematocrit is higher"), third-person advice ("users should check"), or
> artefacts — the best of those is `cheque-drops`, where the compound's own name
> opens a sentence as "**Check** Drops is very liver toxic".
>
> **The dose-directive claim does not survive at all: 1 of 192, and
> `Practical Takeaways` scores zero.** 237 takeaway sentences do carry a dose
> number, which is what the audit appears to have counted, but they are
> descriptive and hedged — "typical dosing ranges are", "protocols generally
> suggest", "common bodybuilding protocols run" — which is what the evidence
> rules ask for, not a breach of them.
>
> It is not nothing. `igf-1-lr3` writes "if you go on cycle, you need to make
> sure that you use a testosterone base, perhaps ACG DHEA and pregnenolone", and
> `p5p-b6` writes "take 300-1000 mg per day in divided doses" — both are exactly
> the individualised instruction `CLAUDE.md` prohibits, and one carries a number.
> `vitamin-k1` keeps the speaker's own voice, "guys" included.
>
> At 13 reports a per-section repair call is disproportionate, and the
> stated-facts sweep is evidence that a prompt-level prohibition would not
> reliably hold anyway. The proportionate fix is a line in the writer prompt
> riding along with the next regeneration, plus this detector as a post-run
> check that costs no GPU. Precision is 35% by hand count, so it is a triage
> list to read, not a gate to fail a run on.

**`masteron` lists `base` as an ester**, read off a wiki table's "Compound
Ester" column header. Contract violation, 1 of 36; the same rows did not produce
it on boldenone, primobolan or nandrolone.

**The 85% overlap fallback admits a span that reverses its source.** `boldenone`
carries both *"causes post-injection pain if injected into virgin muscle"* and
*"is post-injection pain free"* from the same evidence item. **This is item 5a,
already measured and deliberately accepted** — an atomic fact restating a
conditional with the condition dropped. Rediscovering it independently is
corroboration, not a new finding.

**`transcription_ratio` cannot separate wiki copying from transcript copying.**
10 of 35 reports sit in the 0.22–0.30 band where the threshold cannot
discriminate; `superdrol` at 0.297 never triggered the guard and publishes "keep
that in mind, guys". Second-person and filler density is the orthogonal signal.

**`CLIP_MARKER` is U+2026 only.** 5 of 35 reports contain it, so the guard does
fire — but ASCII `...` appears in 7 and is never counted. One-line fix,
untaken.

**`asr_corrections.py` has 10 entries and the run surfaced ~20 more**
(`superdrill`, `sexual monoglone`, `rheumatoid count`, `hypatomic`,
`isotretinone`). Applying any of them needs a re-ingest, so it cannot happen
while the run holds the lock. Do **not** add a blanket `trend`→`trenbolone`
rule: `methylene-blue` legitimately uses "the physiological trend".

**`FORMAT.md` §8.3 omits `chunk_id`** from its always-present list, though every
one of ~29,900 evidence records carries it. A parser written strictly from the
contract would not read it.

**`primary_formulation` is present on 0 of 36** with zero rejections — never
proposed, not refused. Seven reports have more than one ester, which is exactly
the condition that makes the field meaningful, and boldenone is FORMAT.md §6.3's
own worked example. The omission path is verified; the present path is
unexercised.

---

## 10 and 11. Schema 6 — done

**Status: shipped 2026-09-05.** `lab_interferences` is retired and `mL`/`tbsp`
are dose units. They went together because both are changes to the same
frontmatter block and a schema bump costs one full regeneration; two bumps cost
two. `REPORT_SCHEMA_VERSION` is 6, `METADATA_FIELDS` is eight keys, `DOSE_UNITS`
is fourteen, and 499 tests pass.

**What the field was, and why removing it was right.** Across the ten schema-5
reports on disk `lab_interferences` fired twice — trenbolone and equipoise, both
`{marker: estradiol, direction: unknown_direction}` — and `unknown_direction` is
the one member of its four-value vocabulary carrying no information. It was not
a grounding failure tuning could recover: `metadata_raw.json` shows the pass
returning `[]` on masteron, omega-3, clomiphene and metformin, so the model
proposed nothing and grounding never got to refuse anything. The corpus does not
discuss assay interference, which is fair for lifter transcripts and a wiki. The
fact moved to `endocrine.assay_interference`, where a domain pass already runs
and carries it for a call it was making anyway.

**It is a different removal from v5's, and that distinction is now written into
the reader.** The two keys v5 dropped were empty in every document ever written,
so nothing that read them lost anything. This one was genuinely populated, so a
v5 document on disk carries real content under a key the contract no longer
names — which is why `normalize()`'s pass-through is load-bearing rather than
tidy, and why "clean up the reader" is the wrong instinct.
`dmm/report_frontmatter.py`, `agents.md` and `FORMAT.md` all say so now.

**Volume units needed two guards the original plan did not name**, and both were
found by reading the code rather than by running it:

- **A volume must never reach `normalized`.** `weekly_amount` was called
  unconditionally, so `5 mL twice a day` would have published
  `{amount_per_week: 70 mL/week}` into the block `FORMAT.md` tells a consumer is
  safe to sum. Adding a `VOLUME_DOSE_UNITS` tuple does not prevent that on its
  own — `ABSOLUTE_DOSE_UNITS` has no runtime references at all, so the "absolute
  set keeps its meaning" argument the plan rested on was not doing any work.
  `weekly_amount` now returns `None` for a volumetric unit.
- **`mL` needed a container guard.** Measured over `transcripts/` and
  `reddit_wiki_dump/`: 618 spans write a figure against `ml`, of which 62 name a
  vial, amp or bottle and 127 more are `N mg/ml` concentrations. "A 10 ml vial"
  states what is in the bottle, and every other gate passes it — real quotation,
  real number, real unit, right compound. `without_container_volumes` strips
  containers and concentrations before the amount is read, mirroring
  `without_lab_units` for `units`, and applies only when the unit being looked
  for is volumetric so it cannot change how a mass dose has ever been read.
  `tbsp` is clean at 39 occurrences.

`DOSING_PROMPT` enumerated the twelve units in prose and now names all fourteen,
with an explicit instruction not to read a concentration or a container as a
dose — shipping the units while the prompt told the model not to use them would
have been its own defect.

**What is not proven yet.** The `endocrine.assay_interference` concern has never
been through a live extraction pass; everything measured so far is retrieval and
grounding, not the model choosing to emit it. Confirming that trenbolone and
equipoise still record the fact — as a concern rather than an array entry — is
part of the item-7 regeneration and is the one remaining proof.

**Corrected while here:** "nine schema-5 reports" appeared in four places and it
is ten, two populated.

## 13. Cross-section fact restatement — the defect found after item 7, one fix measured and rejected

**Where it stands.** Measured, understood, unfixed. Nothing is wired into
generation; `generation.stated_facts` ships off.

**What it is.** Sections restate each other's facts. Across the 192 reports,
4,314 pairs of subsections in different sections promote the same fact, and
**21.8% of every fact promoted corpus-wide restates one an earlier section
already made** — 15% in `mechanism`, 24% in `ped_relevance`, 28% in
`interactions`, 42% in `takeaways`, 0% in `overview` because it is first. 191 of
192 reports carry at least one. It is not thin evidence: r = −0.18 against
`distinct_documents`, and the thinnest 40 reports average 21.0% against 14.9%
for the richest 40. Range runs `primobolan` 0% to `hctz-25mg` 55%.

It is not cosmetic. `l-citrulline`'s `monitoring` section — headed "Bloodwork
and What to Watch" — opens by re-explaining renal conversion of citrulline to
arginine, already said twice, and names no marker at all. The section is not
doing its job.

**`near_duplicate_subsection_titles` cannot see it.** 94% of those 4,314 pairs
carry titles that do not collide. The title metric measures 6% of the problem
and was never a proxy for it.

**Two measurement mistakes worth not repeating.**

- 6-gram Jaccard said there was no duplication at all — 0.022 against a 0.002
  control, nothing above 0.30. A 6-gram needs six consecutive words, so it
  cannot see a paraphrase, and paraphrase is what a writer produces when handed
  the same fact twice. On the organizer's own `key_details` the same pairs score
  0.522 against 0.129.
- Cross-section evidence overlap looked irrelevant at **report** level (0.193
  against 0.176). At **subsection-pair** level colliding pairs share 3.2x the
  evidence ids. The aggregate averaged the signal away.

`work/restatement.py` is the metric that survived: a detail restates an earlier
one when they share a source `chunk_id` **and** their embeddings pass cosine
0.88. Both are required — one chunk supports several facts, and in a report
about one compound everything is somewhat similar to everything. The threshold
was read off the bands, not chosen round: ~0.90 is the same claim reworded,
~0.85 is a benefit and a risk about one topic.

**The fix that was tried, and failed.** Name the already-stated facts in the
organizer prompt, exactly as the title guard names the already-used titles.
Rejected on measurement: five compounds x three seeds on `monitoring`, 78%
restated without it against 79% with it, improving 7 of 15 paired runs. Where it
looked like it worked it had **renamed the subsections and kept the facts** —
the title guard's failure in mirror image. On `hctz-25mg` the organizer copied
seven sentences at cosine 1.000 while holding the list naming them.

The argument for it was that a fact ban is satisfiable where a title ban is not,
because sections reserve 48% of their evidence unused. That was wrong:
`trazodone` reserves 87% and still restates, and `l-citrulline` — the case the
argument was built from — reserves 7%, not the 56% corpus average quoted at the
time. Availability is not the binding constraint.

**What is left, and the trap in it.** The organizer emits **8,343**
`belongs_elsewhere` entries across the corpus, in every one of the 192 reports,
naming material it believes belongs in a different section. Nothing reads the
field. A cross-section reconciliation pass — one call per report seeing all nine
plans and reassigning duplicated facts — is the obvious candidate and would
finally consume it.

The trap: that is another prompt-level constraint on the same model that just
copied seven sentences verbatim while told not to. It needs its own eval before
it goes near a draft, and the risk that it files a fact under a wrong home is
unmeasured. Do not build it on the strength of being the last option standing.

**Also true, and not actionable yet.** Between-seed variance dwarfs every effect
here — `trazodone` treated runs at 29%, 100% and 50% across three seeds. The 192
reports are a single `organizer_seed: 7` draw of a highly variable process.

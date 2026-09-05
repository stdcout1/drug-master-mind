# TODO

An ordered execution plan, not a list of unrelated known issues. Each entry says
where it stands today, what is left, why it is worth doing, what it measured,
and the traps that are already known — so the decision to spend the time can be
made with the numbers in front of it.

**Read the order as a dependency chain.** Items 1 to 5 change what a report
contains or how reproducibly it is produced. Item 6 is compute, not
architecture. Item 7 pays the one expensive regeneration, once, after everything
above it has stopped changing the output. Doing 7 earlier means doing it twice.

**Items 1 to 6 are done.** Item 6 completed on 2026-09-04 — 168,069 facts across
all 854 sources — and its validation, the **evidence graph**, and the cost
figures item 7 plans against were all re-measured against the finished corpus.
**HyPE, the other channel item 8 held back, has not been tested**; item 8 now
carries the procedure and what it would cost. What is left is a store-deployment probe (item 6a), a
schema decision (items 10 and 11, which ship together), the regeneration itself
(item 7), and two recorded non-fixes (5a, 9). The one open question that blocks
nothing else is item 11's choice of how to record a volumetric dose.

**Items 1 to 5 are done and measured against the live index.** The schema is
final at version 5 and nothing above item 6 is still changing what a report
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

All three generative stages now have a seed and all three default to `null`:

```yaml
generation:
  writer_seed: null
  organizer_seed: null
  metadata_seed: null
```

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
reason. What must not happen is this item sitting open as though the cheap
option were still available.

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
must keep working correctly in it. `README.md`'s **Current limitations** still
describes the 22-source state; its figures need refreshing when this is done.
*(Done — the section was rewritten against the finished corpus on 2026-09-04.)*

---

## 6a. Get Qdrant out of embedded local mode, or decide not to

**Status:** open, unmeasured, and it is now the cheapest hour available. This
item exists because item 6 moved the bottleneck, and item 7's budget is the
thing that pays for it either way.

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
runs locally with no hosted dependency — `README.md` says so in its first
paragraphs. If step 1 shows a small gain, the honest outcome is to record the
number here and keep embedded mode, and item 7 pays 83 hours once. That is a
legitimate result and this item should not be treated as a foregone conclusion.

**Sequencing.** Do step 1 before the item 7 regeneration, because 13-plus hours
is worth an eight-minute probe. Do not do steps 2 to 4 *during* the regeneration
— a store migration and a 138-compound run must not be in flight together.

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

The expensive final command is approximately:

```powershell
python rag_pipeline.py bulk --force
```

**Re-measured after items 1 to 5 landed, on this machine, against the live
index.** The old figure of roughly thirteen minutes a compound is stale and the
new one is not a guess:

| | before | after items 1–5 | after item 6 |
|---|---|---|---|
| metadata stage alone | ~1 min (3 calls) | 7m45s (20 calls) | **14m25s** (31 calls) |
| full nine-section report | ~13 min | 26m36s | **36m00s** |
| `llm_calls` per compound | ~48 | 67 | **77** |
| 138 compounds | ~30 h | ~61 h | **~83 h** |

**Eighty-three hours is the number to plan the bulk run against**, and the third
column is not more model work — it is the fact collection. Of the 14m25s
metadata stage, model time is 8m41s (`metadata` 299.6s, `metadata_risk_domain`
221.8s), leaving about **5m44s of retrieval and embedding** per compound against
a collection that went from 39,652 to 168,069 points. Embedded Qdrant prints a
warning above 20,000 points on every single run and this is what it is warning
about.

That reorders the levers. The prompt-side saving has already been taken (item 8)
and is now worth nothing in wall time; **the cheapest remaining hour is a Qdrant
deployment change, not a narrower window or a shorter prompt.** That is item 6a,
which is unmeasured and worth about 13 of these 83 hours on the metadata stage
alone. Its first step is an eight-minute probe, so run it before committing this
budget — and do not run its migration during the regeneration.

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

**Mitigated, not fixed: repeated subsection titles.** 17 of the 27 reports on
disk reuse a `###` title; halotestin repeats one six times, and masteron repeated
one three times with jaccard ≈ 0.40 between the bodies. The organizer's "already
covered" block had been one semicolon-joined line per section, which is easy to
skim past; it is now one line per title and the instruction names near-duplicates
explicitly. `repeated_subsection_titles` is in the stats block so the next bulk
run says whether that was enough. **It probably is not** — this is a prompt
mitigation for a model behaviour, and the honest next step is to measure it over
a full regeneration before deciding whether the organizer needs a deterministic
guard.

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

## 10. Retire `lab_interferences` in schema 6

**The field does not earn its call.** Across the nine schema-5 reports on disk it
is populated twice — trenbolone and equipoise — and both records are identical in
shape:

```json
{"marker": "estradiol", "direction": "unknown_direction", "evidence_refs": [...]}
```

`LAB_DIRECTIONS` has four values and the only one ever produced is
`unknown_direction`, which is the one that carries no information. So the field
as actually populated says "estradiol, somehow" on two 19-nor compounds and
nothing at all on the other seven. Its evidence is real — a transcript states
outright that trenbolone "will count as estrogen… a false estrogen reading" — but
one true marker on two compounds does not need a top-level array, a closed
four-member direction vocabulary and a retrieval objective.

**It is not a grounding failure, so tuning will not recover it.**
`metadata_raw.json` shows the pass returning `{"lab_interferences": []}` on
masteron, omega-3, clomiphene and metformin. The model proposes nothing;
grounding never gets the chance to reject anything. The corpus simply does not
discuss assay interference, which is a reasonable thing for a corpus of lifter
transcripts and a wiki not to discuss.

**What it costs.** One model call per report inside the `metadata` role, which
ran 52s per call on metformin. Over the 138 compounds of the item-7 regeneration
that is roughly two hours of GPU for two estradiol records.

### What removing it involves

Removing a key is a schema bump — FORMAT.md 3 promises a consumer that keys are
not renamed or repurposed across versions — and the v4→v5 removal of
`reported_concentrations` and `source_disagreements` is the precedent to copy.

- `REPORT_SCHEMA_VERSION` → 6, with the reasoning comment extended in
  `dmm/generation/report_builder.py`.
- Drop `lab_interferences` from `METADATA_FIELDS` and delete `LAB_DIRECTIONS`
  from `dmm/generation/metadata.py`; drop the `lab_interference` objective from
  `config/metadata_objectives.yaml` and its grounding branch from
  `dmm/generation/metadata_grounding.py`.
- FORMAT.md: delete 6.9, drop `lab direction (4)` from the closed-vocabulary
  checklist in 9, add the v6 row to the schema table in 3, and drop
  `lab_interferences` from the v6 key list in 5.
- **`dmm/report_frontmatter.py` keeps reading it.** A v5 document on disk carries
  the key and must keep round-tripping, exactly as a v4 document still carries
  its two dead keys. `normalize` passes unrecognised keys through, so this is
  already true; the point is not to "tidy" it away. Removing it from the reader
  would make the reader lossy against the documents it exists to read, which is
  the mistake that module's docstring was written to prevent.
- `tests/test_format_doc.py` asserts the version table row; `tests/test_frontmatter.py`
  pins `REPORT_SCHEMA_VERSION == 5` and needs both a v5 round-trip case and the
  new constant.

**Do it before the item-7 regeneration, not after** — a bulk run is what rewrites
every report to the new schema, and doing it in the other order means paying for
the pass 138 times and then regenerating again.

### The fact has been moved already; the removal is what is left

`endocrine.assay_interference` now exists in `config/metadata_objectives.yaml`,
with the four assay-targeted queries the endocrine domain needed to reach the
evidence. **Queries are retrieval, not a model call** — the domain pass is one
call however many feed its window — so the concern costs nothing per report and
the `lab_interference` objective's call is now pure saving.

Six of the eight spans that grounded on the trenbolone and equipoise runs match
the new concern; the two that do not are supporting detail, and one span is
enough to ground. `tests/test_metadata.py::test_the_endocrine_domain_can_carry_an_assay_interference`
pins all five load-bearing phrasings plus the negative control that keeps a
genuinely raised level from reading as a misread test.

### Verified: the evidence reaches the endocrine window, at no cost

Measured on both compounds at the shipped 36-item window. The condition was that
the estradiol-assay passages land **and** no previously-cited endocrine passage
be pushed out; the first attempt used four queries and failed the second half, so
it ships with two:

| queries added | tren endocrine | tren assay | eq endocrine | eq assay |
|---|---|---|---|---|
| none | 4/6 | 1/4 | 1/2 | 0/3 |
| **immunoassay, cross reactivity** | **4/6** | **2/4** | **1/2** | **1/3** |
| plus assay interference, false estrogen reading | 3/6 | 3/4 | 1/2 | 2/3 |

Grounding needs one supporting span, not all of them, so the third row's extra
passage is worth less than the endocrine passage it costs trenbolone. Two
queries, zero displacement, and both compounds keep evidence the concern can
ground on. Re-measure before adding a third.

Note the `none` row: equipoise reaches **no** assay passage without them, so the
queries are what make the fact survive the move at all.

### What is left

Run the removal checklist above, regenerate, and confirm trenbolone and equipoise
still record the fact — as an `endocrine` concern rather than a
`lab_interferences` entry. That regeneration is the only remaining proof, because
the concern has never been through a live extraction pass; everything measured so
far is retrieval and grounding, not the model choosing to emit it.

## 11. Volumetric dose units, for the same schema change as item 10

`DOSE_UNITS` is a closed twelve-member enum — `mcg`, `mg`, `g`, `IU` and eight
per-kilogram forms — and FORMAT.md 9 tells a consumer it may be switched on
exhaustively. So a compound the corpus doses by volume cannot be recorded at all.
On the omega-3 run two entries were refused with `no amount with a supported
unit`:

```json
{"unit": "tbsp", "value": 1}
{"unit": "mL",   "value": 5}
```

Both are correct refusals against the current contract, and both are real dosing
the report now does not carry. This is not rare: liquid is the ordinary form for
fish oil, MCT oil, liquid carnitine, and the research-liquid presentations of
clenbuterol and T3, which is a large part of the OTC and fat-loss categories.

**Ship it with item 10.** Both are schema changes to the same frontmatter block,
and one bump costing one regeneration is much cheaper than two.

### The decision, which is not just "add mL"

A volume is not a dose. `5 mL` means nothing without a concentration, and the
concentration is a separate fact that often is not in the same passage — this is
exactly the reasoning that removed `reported_concentrations` in v4→v5. Three
options, in the order they should be considered:

1. **Add `mL` and `tbsp` to `DOSE_UNITS` and stop.** A consumer displays "5 mL"
   as reported and never converts. Cheapest, honest, and consistent with
   `injection` being deliberately weaker than `intramuscular` — the record says
   what the source said. `tbsp` needs a spelling table (`tablespoon`,
   `tablespoons`, `tbsp`, `tbs`) the way the mass units have one.
2. **Add them alongside a `basis: volume` marker**, mirroring
   `basis: body_weight`, so the existing rule "never sum or compare a
   body-weight figure with an absolute one" extends to volume for free, and a
   consumer already handling `basis` needs no new branch.
3. **Do not add them, and record the refusal instead.** Requires nothing new in
   the contract, but leaves the field silently empty for a whole product class,
   which is the failure `[]` never means "none" exists to paper over.

Option 1 is the recommendation. Option 2 is better if anything downstream ever
does arithmetic on doses.

### If it ships

- `ABSOLUTE_DOSE_UNITS` is the wrong home — those are mass and IU. Add a
  `VOLUME_DOSE_UNITS` tuple and fold it into `DOSE_UNITS` the way
  `WEIGHT_BASED_DOSE_UNITS` already is, so the "absolute" set keeps its meaning
  and `normalized.amount_per_week` never derives a volume.
- FORMAT.md 6.5 states twelve units and 9 lists `dose unit (12)`; both are
  asserted by `tests/test_format_doc.py` and both need the new count.
- Spelling tables in `config/metadata_objectives.yaml` for each new unit,
  remembering the 24-entry cap noted in `agents.md`.
- A grounding test named for the failure: `5 mL` grounds, and `5 mL` is never
  reconciled against a `mg` figure in the same entry.

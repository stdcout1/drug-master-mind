# Report format

The parsing contract for `drafts/rag/<slug>.md` and its dossier
`drafts/rag/source-dossiers/<slug>.json`.

This document exists because the consumer of these reports does not live in this
repository. It is written to be enough, on its own, to build a deterministic
parser: every key, every value a key may take, which vocabularies are closed and
which may grow, and what each value does and does not assert. Nothing here is
inferred from an example — the vocabularies are transcribed from the constants
and configuration files named beside them, and the paths to those files are
given so a parser can be regenerated when they change.

Read it top to bottom once. §1–§3 are the file and how to open it, §4–§6 are the
frontmatter, §7 is the body, §8 is the dossier, and §9 is a checklist for the
implementation.

---

## 1. The two artifacts

| artifact | path | what it is |
|---|---|---|
| report | `drafts/rag/<slug>.md` | YAML frontmatter + Markdown prose |
| dossier | `drafts/rag/source-dossiers/<slug>.json` | the provenance behind it |

Both paths are configurable (`report.output_dir`, `report.dossier_dir` in
`config/pipeline.yaml`) but the pairing is by `<slug>` and is stable.

The dossier's `draft_sha256` is the SHA-256 of the report file's exact bytes
(UTF-8). A parser that reads both should verify it; a mismatch means the two are
from different runs and the `evidence_refs` in the frontmatter may not resolve.

Both files are UTF-8. The report always ends with a single trailing newline.

---

## 2. Opening the report

```
---\n
<YAML block>
---\n
<Markdown body>
```

The reference reader is `dmm/report_frontmatter.py` (`split`, `read`,
`normalize`, `render`). The algorithm is:

1. If the text does not start with `---`, there is no frontmatter: the mapping is
   empty and the whole text is the body. This is not an error.
2. Otherwise scan forward for the first line whose stripped content is exactly
   `---`. Everything between the two delimiters is the YAML block; everything
   after is the body, with leading newlines stripped.
3. Parse the block with a safe YAML loader. If it fails to parse, or does not
   produce a mapping, treat the document as having no frontmatter rather than
   raising.

The block is emitted by `yaml.safe_dump(..., sort_keys=False,
allow_unicode=True, default_flow_style=False, width=100)`. Consequences a parser
should know:

- Key order is insertion order, not alphabetical. **Do not rely on order** —
  read by key.
- Lists are block-style (`- item` on its own line), never `[a, b]`.
- Strings are quoted only when YAML requires it. `cas_number: ''` is an empty
  string; a `generic_name` that would otherwise parse as a boolean (`no`, `on`,
  `y`) is quoted. Use a real YAML parser, never a line-by-line regex.
- Long values wrap at column 100. A folded scalar is still one string.

---

## 3. Schema versions

`schema_version` is an integer. Four versions are in circulation.

| version | contains |
|---|---|
| 3 | `schema_version`, `name`, `generic_name`, `aliases`, `drug_classes`, `cas_number`, `atc_code` — and nothing else |
| 4 | all of the above plus a structured metadata block of eleven keys, four of which were always `[]` |
| 5 | all of the above plus the structured metadata block in §5, then of nine keys |
| 6 | all of the above, with `lab_interferences` removed and two volume units added to `unit` |

A schema-3 report carries no `esters` key at all. **Normalise all four into one
shape**: fill every missing key with its empty value (`[]` for arrays, `""` for
strings, `{}` for `primary_formulation`) so downstream code never branches on the
version. That is what `normalize()` does, and it is the recommended behaviour for
any reimplementation.

**What changed in 5.** `risk_domains` and `lab_interferences` are populated
rather than always empty. `reported_concentrations` and `source_disagreements`
are **removed**: they were declared in 4 and nothing ever filled them, and a
permanent empty placeholder is worse than an absent key because it promises a
value nothing is going to supply. A v4 document still carries both, and a reader
that keeps unrecognised keys keeps them.

That removal is why the number moved. A key disappearing is not what 4 promised,
so 4 is now documented as a version that carried two keys nothing filled, and 5
is the version that stopped. **No key was renamed or repurposed**, in this
version or any other; that guarantee still holds and is the one worth relying on.

**What changed in 6.** Two changes, batched into one version because a schema
change costs a full regeneration and two of them cost two.

`lab_interferences` is **removed**. Unlike v5's removals it was a working field
with an extractor, a grounding rule and a closed direction vocabulary — it was
removed because it did not earn its own retrieval objective and model call, not
because nothing filled it. Across the ten v5 reports it was populated on two,
both `{marker: estradiol, direction: unknown_direction}`, and `unknown_direction`
is the member of that vocabulary carrying no information. **A v5 document still
carries the key and a reader that keeps unrecognised keys keeps its content** —
which matters more here than it did in v5, because this content is real rather
than an empty placeholder. The underlying fact was not dropped: it is now
recorded as an `assay_interference` concern under the `endocrine` risk domain,
so a consumer looking for it should look there.

`unit` gains `mL` and `tbsp` (§6.5), so a compound the corpus doses by volume can
record a dose at all. A volume is never converted to a mass and never carries a
`normalized` block; see §6.5 for why.

Two rules for forward compatibility:

- Carry through any key you do not recognise rather than dropping it. A future
  schema will add keys before it changes existing ones.
- Treat an unknown `schema_version` greater than 6 as 6 plus unknown extras. The
  keys documented here are not renamed or repurposed across versions.

---

## 4. Frontmatter: the base fields

Present in every version.

| key | type | notes |
|---|---|---|
| `schema_version` | int | `3`, `4`, `5` or `6`. Non-integer or missing reads as `0`. |
| `name` | string | Display name, title-cased from the report's compound name. Never empty in practice. |
| `generic_name` | string | The compound name lower-cased. **Not** a curated INN — it is `name.lower()`. |
| `aliases` | list[string] | Alternative names from the compound catalog. May be empty. Free text, no vocabulary. |
| `drug_classes` | list[string] | Canonical class ids the sources state for this compound. Populated; may be empty. See §4.1. |
| `cas_number` | string | **Always `''`.** Declared placeholder. |
| `atc_code` | string | **Always `''`.** Declared placeholder. |

The two placeholders are part of the contract so the shape does not change when
they are eventually filled. Render them as absent, not as known-empty.

### 4.1 `drug_classes` — list[string]

Canonical class ids, extracted by the identity pass and grounded like everything
in §5. The list lives in `config/metadata_objectives.yaml` under `drug_classes:`
and grows under the same rule as routes (§6.1): handle an unknown id by passing
it through rather than by failing.

```
adaptogen  amino_acid  ampk_activator  anabolic_androgenic_steroid  androgen
antihistamine  antioxidant  aromatase_inhibitor  benzodiazepine  beta2_agonist
bioregulator  biguanide  cholinergic  designer_steroid  dht_derivative
diuretic  dopamine_agonist  eugeroic  fatty_acid  five_alpha_reductase_inhibitor
glp1_receptor_agonist  glucocorticoid  gonadotropin  growth_factor
growth_hormone  growth_hormone_secretagogue  herbal_extract  insulin_analog
mineral
myostatin_inhibitor  nootropic  nortestosterone_derivative  nsaid  opioid
pde5_inhibitor  peptide  ppar_agonist  probiotic  progestin  prohormone
prolactin_inhibitor  racetam  sarm  serm  sglt2_inhibitor  ssri  statin
stimulant  testosterone_derivative  thyroid_hormone  vitamin
```

A compound may hold several: a 19-nor anabolic steroid is both
`anabolic_androgenic_steroid` and `nortestosterone_derivative` when the passages
say both.

**An empty list reads exactly like every other empty array here** (§5.1): this
document records no class metadata. It is not a statement that the compound
belongs to no class, and a report generated before this field was populated —
any schema-3 document, and any v4 report written before it landed — also reads
back as `[]`.

Two things this field is not, both of which sources write in the same sentence
as a real class and both of which are refused rather than recorded: the class of
a drug taken **alongside** this one ("run an aromatase inhibitor with it"), and a
class this compound merely **affects** ("suppresses gonadotropins"). A class is
only recorded when the quoted span names this compound and its class together.

---

## 5. Frontmatter: the structured metadata block (v6)

Eight keys, listed here in the order they are written. **Seven are always
present**, possibly empty. `primary_formulation` is the single exception: it is
omitted entirely when unsupported, so a parser must default it rather than
index it.

| key | type | always present | populated |
|---|---|---|---|
| `routes` | list[string] | yes | yes |
| `forms` | list[string] | yes | yes |
| `primary_formulation` | object | **no** | yes |
| `esters` | list[object] | yes | yes |
| `reported_dosing` | list[object] | yes | yes |
| `pharmacokinetics` | list[object] | yes | yes |
| `monitoring` | list[object] | yes | yes |
| `risk_domains` | list[object] | yes | yes |

Every key here has an extractor behind it and every one is grounded in the corpus
the same way. There are no declared-but-empty arrays left.

Older documents carry keys this table does not list, and a reader should pass
them through untouched. A v4 document may carry `reported_concentrations` and
`source_disagreements`, both always empty, and rendering nothing for them is
right. A v5 document may carry `lab_interferences`, and that one is **not**
always empty — two of the ten v5 reports populated it. Render it if you have a
place for it; the same information on a v6 report is an `assay_interference`
concern under the `endocrine` risk domain.

### 5.1 What an empty array means

`esters: []` is a correct and common answer — for metformin, for a peptide, for
anything not esterified. It means **this document records no ester metadata**. It
does not mean the compound has no esters, and it must never be displayed as a
claim that it has none. The same reading applies to every array here: absence is
a statement about the corpus that was indexed, not about the compound.

There are no placeholder values anywhere in this schema. You will never see
`ester: none`, `route: n/a`, or `unit: unknown`. If a value is not there, the key
is absent or the array is empty.

### 5.2 Omitted vs. null inside an object

Inside an object, a field the source did not support is **omitted**. It is never
`null` and never an empty string. So:

```yaml
- context: community_report
  reported_text: 50 milligrams of Trenbolone base per ampule
  dose: {value: 50, unit: mg}
  ester: hexahydrobenzylcarbonate
  evidence_refs: [E20]
```

has no `frequency`, no `normalized`, no `routes`, no `duration`, no `nuance` —
because the source stated none of them. Use `.get()` semantics throughout; never
assume a key.

---

## 6. Field reference

### 6.1 `routes` — list[string]

Canonical route ids. Closed at parse time in the sense that a value outside this
list will not appear, but the list itself lives in `config/metadata_objectives.yaml`
under `routes:` and **may gain members**. Handle an unknown id by passing it
through rather than by failing.

```
buccal  inhaled  injection  intramuscular  intranasal
intravenous  oral  subcutaneous  sublingual  transdermal
```

`injection` is deliberately weaker than the others. It means *a source said this
is injected and did not say where*. Do not display it as a peer of
`intramuscular` and do not resolve it into one; if both appear, the specific
route is the stronger claim and `injection` is a separate, coarser source
statement.

A route in this list may have arrived from the identity extraction pass or been
promoted from a `reported_dosing` entry's own `routes`. Both are grounded the
same way; the frontmatter does not distinguish them. The dossier does (§8.3).

### 6.2 `forms` — list[string]

Canonical dosage-form ids, from `config/metadata_objectives.yaml` under `forms:`.
Same growth rule as routes.

```
capsule  injectable_oil  injectable_solution  injectable_suspension
lyophilized_powder  nasal_spray  oral_solution  oral_suspension
pellet  tablet  transdermal_cream  transdermal_gel  transdermal_patch  troche
```

### 6.3 `primary_formulation` — object, key omitted when absent

```yaml
primary_formulation:
  ester: undecylenate
```

Exactly one key, `ester`, whose value is always an `id` that also appears in
`esters[]`. Present only when the sources distinguish the form the compound is
*usually* sold or discussed as from the other forms that exist. Default it to
`{}` and treat `{}` as "not distinguished".

**Measured over the 192 reports on disk: it is populated on none of them.** Only
8 compounds carry any `esters[]` at all — `testosterone`, `trenbolone`,
`nandrolone`, `boldenone`, `masteron`, `primobolan`, `dhb`, `ment` — and this
field can only ever point into that list, so those 8 are the only candidates. On
all 8 the extractor returns `{}`: where several forms are equally common, as
testosterone enanthate and cypionate are, there is no single usual form to name.

A consumer should therefore treat this field as **reserved rather than
available** — handle it if present, but do not build a view that depends on it.

### 6.4 `esters` — list[object]

```yaml
esters:
- id: undecylenate
  name: Undecylenate
  compound_name: Boldenone undecylenate   # omitted when no source wrote one
  aliases: []
  evidence_refs: [E12, E93]
```

| field | type | present |
|---|---|---|
| `id` | string | always |
| `name` | string | always |
| `compound_name` | string | only when a source wrote the full name |
| `aliases` | list[string] | always (may be empty) |
| `evidence_refs` | list[string] | always in practice; treat as optional |

`id` is a normalised identifier: lower-case ASCII letters and digits, starting
with a letter, 3–64 characters, matching `^[a-z][a-z0-9]{2,63}$`. It is derived
from the spelling a source used by collapsing case, spacing, hyphens and accents
and stripping a leading parent-compound word — so `Boldenone undecylenate`,
`boldenone-undecylenate` and `Undecylenate` all yield `undecylenate`.

The ids this pipeline recognises without corroboration (from
`config/metadata_objectives.yaml` under `esters.vocabulary`):

```
acetate  acetonide  benzoate  butyrate  caproate  cypionate  decanoate
dipropionate  enanthate  hemisuccinate  heptanoate  hexahydrobenzylcarbonate
isocaproate  laurate  phenylpropionate  propionate  undecanoate  undecylenate
valerate
```

**An id outside that list can and does appear.** An unrecognised ester name is
promoted when at least `metadata.esters.min_sources_for_unlisted` (default 2)
distinct sources write it — which is how a real ester this vocabulary has not met
gets through while a single mis-transcription does not. A parser must therefore
treat `id` as an open string and use the list above only for display niceties,
never as a validation gate.

`aliases` holds other spellings **of this same ester**, never a different ester.
Two entries in `esters[]` are always two chemically distinct esters.

### 6.5 `reported_dosing` — list[object]

The largest field, and the one whose semantics matter most.

```yaml
reported_dosing:
- context: performance_use_report
  reported_text: many bodybuilders run 300 to 500 milligrams a week
  dose: {min: 300, max: 500, unit: mg}
  frequency: {count: 1, period: week}
  normalized:
    amount_per_week: {min: 300, max: 500, unit: mg/week, derived: true}
  ester: undecylenate
  routes: [intramuscular]
  duration: {min: 12, max: 16, unit: week}
  nuance: [The author distinguishes this from a lower starting range.]
  evidence_refs: [E19]
```

| field | type | present |
|---|---|---|
| `context` | string (closed vocabulary) | always |
| `reported_text` | string | almost always; treat as optional |
| `dose` | Quantity | always |
| `frequency` | Frequency | only when a source stated a schedule |
| `normalized` | object | only when `frequency` is present |
| `ester` | string | only when attributed to an ester in `esters[]` |
| `routes` | list[string] | only when a source named a route |
| `duration` | Quantity (`unit` in day/week/month) | only when a source stated one |
| `nuance` | list[string] | only when there is context the numbers lose |
| `evidence_refs` | list[string] | always in practice |

#### `context` — closed vocabulary, exactly eight values

Defined in `dmm/generation/metadata.py` as `DOSE_CONTEXTS`. This is a **closed
contract**: a ninth value will not appear without a schema version bump. It is
safe to model as an enum and to switch exhaustively.

| value | meaning |
|---|---|
| `approved_human` | an approved indication or prescribing information for people |
| `off_label_human` | prescribed to people for something other than the approved use |
| `clinical_trial` | a dose given to participants in a study |
| `case_report` | a single published patient |
| `observational` | a survey or cohort describing what a population was taking |
| `performance_use_report` | a source describing common bodybuilding or performance practice |
| `community_report` | a forum, wiki or community account |
| `author_opinion` | the speaker or author describing what they themselves use or advise |

There is deliberately **no veterinary, animal_study or animal_experiment value**,
and there never will be. Animal literature stays in the corpus and can support
the prose; a dose given to animals has no representation in this schema and does
not appear in `reported_dosing` under any context. A consumer therefore does not
need to filter for it.

The context is classified from what the passage says, not from the kind of
document it came from: a transcript quoting a study can be `clinical_trial`, and
a wiki page summarising prescribing information can be `approved_human`.

#### `dose` — Quantity

```
{value: N, unit: U}                      a single figure
{min: N, max: M, unit: U}                a range
{value: N, unit: U, basis: body_weight}  per unit of body weight
```

Exactly one of these two shapes: either `value`, or `min` **and** `max`. Never
all three, never a lone `min`. A range whose ends are equal is emitted as a
`value`.

`unit` is one of fourteen, from `DOSE_UNITS`. **Closed vocabulary.**

| absolute | per body weight | by volume |
|---|---|---|
| `mcg` `mg` `g` `IU` | `mcg/kg` `mg/kg` `g/kg` `IU/kg` `mcg/lb` `mg/lb` `g/lb` `IU/lb` | `mL` `tbsp` |

`basis` is present **only** on a per-body-weight quantity, where its value is
always the string `body_weight`. It is carried explicitly so a consumer can tell
the two kinds apart without parsing the unit string.

Rules a parser and a display layer must respect:

- **Never add an absolute figure to a per-weight one.** `5 mg/kg` is not a dose
  until a body mass is chosen, and this pipeline never chooses one.
- **Never convert a volume to a mass, or compare one with a mass.** `5 mL` is not
  a dose until a concentration is known, and the concentration is a separate fact
  that is usually not in the same passage — so it is not recorded and must not be
  guessed. Two products dosed at `5 mL` are not necessarily the same dose. A
  volumetric entry therefore never carries `normalized` (§6.5), even though the
  weekly arithmetic would be trivial: the figure would be summable only against
  another volume of the same preparation, and nothing here says what that is.
- **Pounds are not converted to kilograms**, and `mcg` is not converted to `mg`.
  The figure and the unit are the ones the source wrote. If you want a common
  unit, do the conversion in the consumer and label it as yours.
- Numbers are YAML ints when integral and floats otherwise. `175` and `3.5` are
  both possible; parse as a number, not as an int.
- The amount is always greater than zero. A source saying "the tolerable dose is
  zero" produces no entry, because that is the absence of a dose rather than one.

#### `frequency` — Frequency

Two shapes, and only two:

```
{count: N, period: P}    N times per P    P in {day, week}
{every: N, unit: U}      once every N U   U in {day, week}
```

`count` and `every` are positive integers. `period` and `unit` are from
`FREQUENCY_PERIODS`, a **closed** two-value vocabulary: `day`, `week`.

The key is **omitted entirely** when the source gave an amount and no schedule.
That is common and is not a defect: display "500 mg, schedule not stated", never
"500 mg per week".

#### `normalized` — derived, never reported

```yaml
normalized:
  amount_per_week: {min: 300, max: 500, unit: mg/week, derived: true}
```

Present only when `frequency` is present. One key, `amount_per_week`, holding a
Quantity plus `derived: true`.

`derived: true` is always there and always `true`. It is the schema saying out
loud that **no source wrote this number** — it was computed here from `dose` and
`frequency` by ordinary arithmetic. Display it as derived, beside the reported
figure, never in place of it:

> Reported: 50 mg every other day — Normalized: ≈175 mg/week

The arithmetic, if you need to verify it:

| frequency | administrations per week |
|---|---|
| `{count: N, period: day}` | `N × 7` |
| `{count: N, period: week}` | `N` |
| `{every: N, unit: day}` | `7 / N` |
| `{every: N, unit: week}` | `1 / N` |

The unit gains a `/week` suffix and is otherwise unchanged: `mcg/day` normalizes
to `mcg/week`, not to `mg/week`. A per-body-weight dose normalizes the same way
and stays per-body-weight — `5 mg/kg/day` becomes `35 mg/kg/week` and keeps
`basis: body_weight`. Ranges scale at both ends and stay ranges.

#### `ester`, `routes`, `duration`, `nuance`

`ester` is an `id` that also appears in `esters[]`; an attribution that cannot
point at an ester in this document's own list is dropped rather than published.

`routes` is a **list**, always, even with one member — sources name more than one
("50 to 75 milligrams intramuscularly or subcutaneously weekly") and a singular
field lost both. Values are route ids from §6.1.

`duration` is a Quantity whose `unit` is from `DURATION_UNITS`, a **closed**
vocabulary: `day`, `week`, `month`.

`nuance` is a list of short free-text notes, each traceable to the cited
evidence. It carries what the numbers alone lose — that a range was described for
experienced users, that it was reported alongside testosterone. It is prose and
has no vocabulary; render it verbatim.

#### Entries are never merged across sources

Three sources reporting 200–300, 300–500 and 500 mg/week produce **three
entries**. They are not merged into 200–500 and not averaged into 350. Two
entries are collapsed into one only when their entire structured payload is
identical — context, dose, frequency, ester, routes, duration and every nuance
line — and then their `evidence_refs` are unioned. A single differing nuance line
keeps them apart, deliberately.

So a consumer must expect several entries with overlapping ranges, and must not
present them as one consensus figure. They are separate reports and the
disagreement between them is information.

### 6.6 `pharmacokinetics` — list[object]

```yaml
pharmacokinetics:
- parameter: active_life
  min: 2
  max: 3
  unit: day
  ester: acetate          # omitted when unattributed
  evidence_refs: [E31]
```

The Quantity is **flattened onto the object** here — `value`/`min`/`max`/`unit`
are top-level fields of the entry, not nested under a `dose` key. Same
one-of-two-shapes rule as §6.5.

`parameter` is from `PK_PARAMETERS`, a **closed** vocabulary of eight:

```
half_life  terminal_half_life  active_life  release_duration
duration_of_action  time_to_peak  clearance  bioavailability
```

These are distinct quantities and are never collapsed into one another. A source
reporting "active life: 2–3 days" supports `active_life` and says nothing about a
terminal half-life. Do not merge them in the display either.

`unit` is from `PK_UNITS`, **closed**:

```
minute  hour  day  week  month  percent  L/h  mL/min
```

Two entries with the same `parameter` and different figures is a **correct**
result, not a duplicate to resolve: sources disagree about half-lives, and both
are recorded. Group by parameter for display; do not pick a winner.

### 6.7 `monitoring` — list[object]

```yaml
monitoring:
- marker: hematocrit
  category: hematology
  relevance: high         # omitted when the source gave none
  evidence_refs: [E91]
```

| field | type | present |
|---|---|---|
| `marker` | string | always |
| `category` | string | always in practice (every known marker has one) |
| `relevance` | `high` \| `moderate` \| `low` | only when a source supported one |
| `evidence_refs` | list[string] | always in practice |

`marker` ids come from `config/metadata_objectives.yaml` under
`monitoring_markers:` and **may grow**. The 47 currently recognised:

```
alp  alt  apob  ast  bilirubin  blood_glucose  blood_pressure  body_temperature
bun  cortisol  creatinine  crp  cystatin_c  egfr  estradiol  estrone
fasting_glucose  fasting_insulin  ferritin  free_t3  free_t4  free_testosterone
fsh  ggt  hba1c  hdl  heart_rate  hematocrit  hemoglobin  igf_1  ldl  lh
lipoprotein_a  platelets  prolactin  psa  red_blood_cells  semen_analysis  shbg
testosterone  total_cholesterol  total_t3  total_t4  triglycerides  tsh  uacr
uric_acid
```

Not all of them are blood tests. A marker here is something a cited passage
gives a reason to watch, and `body_temperature` earns its place the same way any
of the others do — on a thermogenic the corpus instructs it directly.

`category` comes from `marker_categories:` in the same file. Currently:

```
cardiovascular  endocrine  glucose_metabolism  hematology  hepatic
inflammation  lipids  metabolic  renal  reproductive
```

This is **not** the same vocabulary as `risk_domains` (§6.8). `inflammation` is a
marker category and not a risk domain; `lipids` and `glucose_metabolism` are
marker categories and are *deliberately* not risk domains, because they name a
marker group rather than a body system. Do not conflate the two lists, and do not
map one onto the other.

A marker is here because a cited passage gave a reason to watch it **for this
compound**. This is not a bloodwork panel and must not be presented as one. A
marker's absence means the indexed corpus gave no such reason — a statement about
the corpus, never about the compound, and never a statement that the compound
does not affect it.

### 6.8 `risk_domains` — list[object]

```yaml
risk_domains:
- domain: cardiovascular
  concerns: [blood_pressure_effects, cardiac_remodeling]
  evidence_refs: [E31, E84]
- domain: hepatic
  concerns: [liver_enzymes]
  evidence_refs: [E12]
```

| field | type | present |
|---|---|---|
| `domain` | string, closed vocabulary | always |
| `concerns` | list[string] | always, never empty on an emitted domain |
| `evidence_refs` | list[string] | always in practice |

`domain` is from `RISK_DOMAINS` (16), which is **closed** and may be switched on
exhaustively:

```
cardiovascular  hematologic  hepatic  renal  metabolic  endocrine  reproductive
neurologic  psychiatric  sleep  respiratory  dermatologic  musculoskeletal
gastrointestinal  injection_related  other
```

These are body systems, not markers. LDL, HbA1c, hematocrit and ALT are markers
and appear under `monitoring` (§6.7); `lipids` and `glucose_metabolism` are
marker categories, not domains, and both fold into `metabolic` here.

`concerns` is the granularity a reader can act on — the specific thing within the
domain that the sources named. Concern ids come from
`config/metadata_objectives.yaml` under `risk_domains:` and are **open**: handle
an unknown id by passing it through, the way route ids are handled (§6.1). A
domain is emitted only when at least one concern under it is grounded, so an
emitted domain never has an empty `concerns` list.

**Every defined domain is explicitly searched for every compound**, with its own
retrieval queries and its own extraction pass. That is what makes the field
systematic rather than a list of whatever the retrieved passages happened to
mention. It is also what makes the absence of a domain readable:

> the indexed corpus did not provide sufficient evidence for this report to
> record it

and **never**:

> this compound has no risk in this domain.

A frontend that renders a missing domain as "no known risk" has made the one
mistake this field cannot survive. The searched-and-empty record lives in the
dossier under `structured_metadata.risk_domain_coverage`, one entry per domain,
which is where a reviewer confirms a domain was explored rather than skipped —
see §8.2. It is not in the frontmatter, because a reader is shown findings and a
reviewer is shown the search.

---

## 7. The body

Everything after the closing `---`.

```markdown
# Trenbolone

## Overview

### Chemical Identity and Classification
<prose paragraphs>

### Pharmacological Profile and Receptor Affinity
<prose paragraphs>

## How It Works
...
```

| level | source | stable? |
|---|---|---|
| `#` | the compound's display name, once, first | yes — equals frontmatter `name` |
| `##` | section heading | from `config/report_sections.yaml`; stable per config |
| `###` | subsection heading | **model-generated free text, different every run** |

The nine sections, in order, with the ids they carry in the dossier:

| id | heading |
|---|---|
| `overview` | Overview |
| `mechanism` | How It Works |
| `ped_relevance` | Why Performance Users Are Interested |
| `pharmacokinetics` | Pharmacokinetics and Practical Behaviour |
| `adverse_effects` | Adverse Effects and Side Effect Burden |
| `interactions` | Interactions and Stacking Context |
| `monitoring` | Bloodwork and What to Watch |
| `long_term` | Long-Term and Cumulative Considerations |
| `takeaways` | Practical Takeaways |

A section with no content is omitted from the body entirely — match `##`
headings against the list rather than assuming all nine are present. Match on the
heading text, and treat the id as the stable key; the headings live in
configuration and could be reworded.

Body prose is plain GitHub-flavoured Markdown: paragraphs, occasional emphasis,
occasional lists. **It contains no citation markers.** There is no `[E12]` in the
prose and no way to link a sentence to a source from the report file alone. If
you need provenance, it is in the dossier and it is attached to metadata items
and to sections, not to sentences.

Two things the prose is not:

- **It is not a source for structured data.** Do not scrape a dose out of a
  paragraph. The frontmatter was extracted from the corpus by a separate pass
  with its own retrieval and its own grounding checks; the prose is downstream
  generated content and grounds nothing.
- **It is not advice.** The whole document reports what sources said. Dose
  entries in particular are records with a `context`, and a display that turns
  `performance_use_report` into a recommendation is misrepresenting the file.

---

## 8. The dossier

`drafts/rag/source-dossiers/<slug>.json`. Top-level keys:

| key | type | contents |
|---|---|---|
| `schema_version` | int | matches the report's |
| `generated_at` | string | ISO-8601 UTC |
| `drug` | string | compound name |
| `aliases` | list[string] | matches the report's |
| `pipeline` | string | `"local-rag"` |
| `corpus` | object | corpus directory and the ingestion manifest summary |
| `models` | object | `planner`, `coverage`, `organizer`, `writer`, `metadata`, `embedding`, `rerank_mode` |
| `retrieval_settings` | object | the retrieval configuration the run used |
| `chunking_settings` | object | the chunk sizes the index was built with |
| `stats` | object | see §8.1 |
| `sections` | list[object] | one per written section |
| `structured_metadata` | object | see §8.2 |
| `draft_sha256` | string | SHA-256 of the report file |

### 8.1 `stats`

Integers unless noted. `metadata_error` is `null` on success and a string when
the metadata stage failed — in which case the report still rendered, with every
structured array empty. **A consumer that cares whether "no esters" means "none
found" or "the stage crashed" must read this key.**

```
sections  sections_with_content  total_queries  total_evidence_items
distinct_sources  distinct_documents  max_items_from_one_source
evidence_reaching_a_writer  llm_calls  llm_attempts  llm_retries
llm_calls_by_role  llm_seconds_by_role  wall_seconds
salvaged_json_responses  planned_details  planned_details_missing
embedding_api_calls  metadata_items  metadata_rejected  metadata_error
transcribed_sections  max_verbatim_ratio  repeated_subsection_titles
```

Every count is for **this report**, not for the process that generated it. Bulk
runs share one model client, and reports written before this was true carry a
running total instead — a dossier whose `llm_calls` is 1152 for nine sections is
reading the process, not the report.

`llm_calls` counts calls; `llm_attempts` counts transport attempts, so
`llm_calls + llm_retries == llm_attempts`. `llm_calls_by_role` splits the calls
by the job each was doing (`planner`, `coverage`, `organizer`, `writer`,
`claim_repair`, `transcription_repair`, `metadata`, `metadata_risk_domain`), and
`llm_seconds_by_role` gives each role's wall-clock. Both are diagnostic: role
names may be added, and a consumer must not switch on them exhaustively.

`transcribed_sections` counts sections whose prose reproduced the evidence block
closely enough to be repaired or flagged, and `max_verbatim_ratio` is the worst
such overlap in the document — a float. `repeated_subsection_titles` counts
`###` titles used more than once across the whole report. All three are quality
telemetry, not contract: they say how much to trust the prose, and a value of
`0` is the healthy reading.

### 8.2 `structured_metadata`

```json
{
  "schema_version": 5,
  "model": "qwen3.5:9b",
  "objectives": [{"id": "identity", "description": "...", "queries": ["..."],
                  "candidates": 441, "retrieved": 60}],
  "fields":   {"routes": [...], "forms": [...], "primary_formulation": {},
               "esters": [...], "reported_dosing": [...],
               "pharmacokinetics": [...], "monitoring": [...],
               "risk_domains": [...]},
  "risk_domain_coverage": [{"domain": "renal", "searched": true, "queries": 8,
                            "retrieved": 41, "evidence_found": 0, "emitted": false}],
  "rejected": [{"field": "reported_dosing", "value": "mg",
                "evidence_ids": ["E2"], "reason": "the unit 'mg' is not in the cited evidence"}],
  "evidence": [ /* provenance records, E1..En */ ]
}
```

`fields` mirrors the frontmatter with two additions per item:

- `evidence_ids` — the same labels as `evidence_refs`, in the same order.
- `supporting_spans` — the verified quotations behind the item:
  `{"text": "...", "evidence_id": "E6", "origin": "text" | "context"}`.
  `origin` says whether the phrase was found in the retrieved passage itself
  (`text`) or in the stored source text surrounding it (`context`).

`rejected` is what the extractor proposed and the grounding checks refused, with
the reason. It is not an error log — it is the difference between "nothing
proposed this" and "something proposed it and it did not hold up", and it is the
first place to look when a field is emptier than expected.

`risk_domain_coverage` carries **one entry per defined risk domain**, whether or
not that domain was emitted, and it is what makes §6.8's invariant checkable from
outside the pipeline:

| key | meaning |
|---|---|
| `domain` | the domain id, from the closed 16 |
| `searched` | that this domain had its own retrieval and its own extraction pass |
| `queries` | how many queries that retrieval issued |
| `retrieved` | passages the domain's own retrieval selected |
| `evidence_found` | concerns that survived grounding |
| `emitted` | whether the domain reached the frontmatter |

A domain with `searched: true`, `retrieved: 41` and `emitted: false` was explored
and the corpus supported nothing. A domain missing from this list was not
explored, which is a different and much weaker statement — verify coverage here,
never from the frontmatter.

`objectives` are `identity`, `dosing` and `pharmacology`,
followed by one `risk:<domain>` objective per configured risk domain, each with
the deterministic query list it expanded to.

### 8.3 Resolving `evidence_refs`

`E<n>` labels are **positional and scoped**. `E12` in the frontmatter means index
12 of `structured_metadata.evidence`, and it is a *different passage* from `E12`
in `sections[0].evidence`. Each section has its own independent scope, and the
metadata block has one of its own. Never resolve a metadata ref against a
section's list, and never carry a label between reports.

To resolve: build `{record["evidence_id"]: record for record in
structured_metadata["evidence"]}` and look the label up there.

Every provenance record carries these keys, always:

```
evidence_id  kind  doc_id  chunk_id  text  source_id  source_type  locator
source_text  context_before  context_after  context  title  url
source_path  source_sha256  matched_queries  channels  score
```

`chunk_id` names the passage the record came from, and a fact carries its
*parent* chunk's. Two records sharing one `chunk_id` came from the same passage,
which is what lets a consumer tell "two sources agree" from "one passage read
twice" — `doc_id` cannot, because a fact has its own.

`kind` is `chunk` or `fact`. `source_type` is `transcript`, `wiki`, `catalog` or
`catalog_stack`.

Type-specific keys are **emitted only when the source has them** — the same
omit-rather-than-null rule as the frontmatter:

| source_type | additional keys |
|---|---|
| `transcript` | `timestamp_start` `timestamp_end` `start_seconds` `end_seconds` `segment_start_id` `segment_end_id` `channel` `upload_date` |
| `wiki` | `wiki_path` `heading` `heading_path` `revision_date` `revision_id` `page_references` |
| `catalog` | `slug` `catalog_id` `category` `subcategory` `field` `variant_of` |
| `catalog_stack` | `slug` `stack_category` `paragraph_index` |

Any record, whatever its source, may additionally carry `category`, `qualifier`
and `entities` when it came from an extracted atomic fact. A fact keeps its
parent chunk's `chunk_id`, `source_id` and `locator`, so provenance resolves
identically whether an item is a chunk or a fact.

`channels` names how the item was reached, and it is diagnostic rather than
contractual: a consumer must not switch on it. Its values are `chunk_dense`,
`chunk_lexical`, `fact_dense`, `fact_lexical`, `entity`, and — when those
optional indexes exist and are enabled — `hype` and `graph`. Both of the latter
two reach *facts* that were already in the corpus: `hype` means a hypothetical
question written about the fact matched the query, and `graph` means the fact
was linked to the risk domain being explored. Neither changes what the record
contains. A question is never stored as evidence and never appears in any of
these fields; the record is the fact, with the provenance the fact has always
had.

`locator` is a human-readable pointer — `"A video title @ 01:20:40-01:21:38"` for
a transcript, a heading path for a wiki page. Display it; do not parse it.

---

## 9. Implementation checklist

A parser is correct when all of these hold.

**Reading**

- [ ] Uses a real YAML parser on the frontmatter block, never regex.
- [ ] Handles a document with no frontmatter without raising.
- [ ] Normalises schema 3 and schema 4 into one shape with empty defaults.
- [ ] Preserves unrecognised keys instead of dropping them.
- [ ] Reads by key, never by position.

**Types**

- [ ] `primary_formulation` defaults to `{}` — it is the one key that may be absent.
- [ ] Every object field is read with `.get()`; nothing assumes a key is present.
- [ ] `dose`/`duration`/PK quantities accept `{value}` **or** `{min, max}`, never both.
- [ ] Numbers parse as float-or-int, not int.
- [ ] `routes` on a dose entry is always a list, even with one member.

**Vocabularies**

- [ ] `context` (8), dose `unit` (14), `period`/`unit` on frequency (2),
      duration `unit` (3), PK `parameter` (8), PK `unit` (7) and risk `domain`
      (16) are modelled as closed enums and may be switched on exhaustively.
- [ ] Route ids, form ids, drug class ids, ester ids, marker ids, marker
      categories and risk `concerns` are modelled as **open** strings; an unknown
      value passes through.
- [ ] No code path treats `[]` as "the compound does not have any".

**Semantics**

- [ ] `normalized.amount_per_week` is labelled derived wherever it is shown.
- [ ] A `basis: body_weight` figure is never summed with, or compared against, an
      absolute one, and is never resolved into an absolute dose.
- [ ] Dose entries are shown as separate reports with their `context`, never
      merged, averaged, or reduced to a single recommended figure.
- [ ] Repeated `parameter` values in `pharmacokinetics` are shown as disagreeing
      sources, not deduplicated.
- [ ] `injection` is displayed as weaker than `intramuscular`/`subcutaneous`.
- [ ] `monitoring` is not presented as a recommended panel.
- [ ] A risk domain that is absent is never rendered as "no risk in this domain";
      it is rendered as nothing, or as "not recorded".
- [ ] A volumetric dose (`mL`, `tbsp`) is never converted to a mass, compared
      against one, or shown with a derived weekly figure.
- [ ] Prose is never parsed for structured values.

**Provenance**

- [ ] `evidence_refs` resolve only against `structured_metadata.evidence`.
- [ ] `draft_sha256` is verified when both files are loaded.
- [ ] `stats.metadata_error` is checked before reporting a field as empty.

---

## 10. Where the vocabularies live

Regenerate this document's lists from these, in this order of authority.

| vocabulary | closed? | source |
|---|---|---|
| `DOSE_CONTEXTS`, `DOSE_UNITS`, `ABSOLUTE_DOSE_UNITS`, `WEIGHT_BASED_DOSE_UNITS`, `BASIS_BODY_WEIGHT`, `FREQUENCY_PERIODS`, `DURATION_UNITS`, `PK_PARAMETERS`, `PK_UNITS`, `RISK_DOMAINS`, `VOLUME_DOSE_UNITS`, `METADATA_FIELDS`, `UNPOPULATED_FIELDS` | **yes** | `dmm/generation/metadata.py` |
| routes, forms, drug classes, ester vocabulary and variants, monitoring markers, marker categories | no — may grow | `config/metadata_objectives.yaml` |
| section ids and headings | no — configuration | `config/report_sections.yaml` |
| frontmatter reader/writer | — | `dmm/report_frontmatter.py` |
| schema version constant | — | `dmm/generation/report_builder.py` (`REPORT_SCHEMA_VERSION`) |

The closed vocabularies are constants in Python precisely so that a consumer
switching on them cannot find a new value one morning because somebody edited a
YAML file. The open ones are corpus spelling policy: adding a route synonym is a
statement about how this corpus writes things, not a change to the contract.

# An OHDSI-style study package, scored against a known truth

A comparative cohort study on the **OMOP CDM v5.4**: ATLAS-exported cohort JSON,
a CohortDiagnostics-style report, and a propensity-adjusted effect estimate. It
runs against a synthetic CDM whose **true causal effect is known**, so every
analysis is reported as a measured bias rather than as an assertion — which is
the one thing a study on real data can never do.

```bash
pip install -r requirements.txt
python scripts/run_study.py                 # whole study, writes results/
python scripts/run_study.py --persons 50000 --db study.sqlite
pytest -q
```

## The question

Among people with type 2 diabetes established on metformin, does initiating an
**SGLT2 inhibitor** rather than a **sulfonylurea** change the one-year risk of
hospitalisation for heart failure?

This is a good test case because the confounding runs **against** the drug:
SGLT2 inhibitors are preferentially given to people who already have
cardiorenal disease, and cardiorenal disease is the strongest predictor of the
outcome. A crude comparison should make the better drug look worse, and it does.

## Results

20,000 simulated people; 8,845 enter the study. True one-year risk difference,
computed by the generator from both potential outcomes: **−1.96 percentage
points** (SGLT2 protective).

| Analysis | Risk difference | 95% CI | Bias | Covers truth |
|---|---:|---|---:|:--:|
| **Crude (no adjustment)** | **+0.0203** | +0.0089 to +0.0317 | **+0.0398** | **no** |
| PS matching (1:1, caliper 0.2 SD) | −0.0230 | −0.0353 to −0.0108 | −0.0035 | yes |
| IPTW (stabilised) | −0.0267 | −0.0389 to −0.0145 | −0.0071 | yes |
| PS stratification (5 strata) | −0.0172 | −0.0287 to −0.0057 | +0.0024 | yes |

**The crude estimate has the wrong sign.** Not merely attenuated — it points the
other way, with a confidence interval that excludes the truth and comfortably
excludes zero. Read without adjustment, this study concludes that SGLT2
inhibitors *cause* heart failure hospitalisation at +2.0 percentage points, when
they prevent it at −2.0. That is channelling by indication doing exactly what it
does in published pharmacoepidemiology, and it is why the propensity step is not
a formality.

**All three adjusted analyses recover the truth, and stratification wins.** PS
stratification — usually treated as the crudest of the three — has the smallest
bias (+0.0024), beating matching (−0.0035) and IPTW (−0.0071). That ordering is
a property of this data-generating process, where the propensity model is
correctly specified and overlap is good; it is not a general result and it is
not evidence that stratification is better. What it does show is that the three
methods disagree by about 0.01 on the risk-difference scale, roughly half the
size of the effect being estimated. Reporting one adjusted number and calling it
*the* answer would hide that.

**Matching discards 883 of 4,271 treated subjects** (20.7%) to the caliper. The
matched estimate is therefore for a different population than the IPTW estimate,
which uses everyone. Both are reported with their effective sample sizes for
that reason — IPTW's effective n is 7,752 of 8,845, so weighting costs about
12% of the study's information.

### Diagnostics

| Check | Value | Threshold | |
|---|---:|---|:--:|
| Cohorts mutually exclusive | 0 shared | 0 | pass |
| Outcome count | 717 | ≥ 100 | pass |
| Max \|SMD\| after adjustment | 0.016 | < 0.1 | pass |
| Clinical equipoise (preference 0.3–0.7) | 0.831 | ≥ 0.5 | pass |
| Max \|SMD\| **before** adjustment | 0.396 | > 0.1 | pass |

That last row is a check that the study was worth doing. If the arms had been
balanced to begin with, adjustment would be untested and the agreement between
methods would mean nothing.

Largest pre-adjustment imbalances, all in the expected direction:

| Covariate | SGLT2 | Sulfonylurea | SMD before | SMD after |
|---|---:|---:|---:|---:|
| eGFR | 75.3 | 83.8 | −0.391 | −0.003 |
| Prior CKD | 16.7% | 5.3% | +0.371 | −0.005 |
| Prior heart failure | 13.7% | 4.8% | +0.312 | −0.006 |
| Age | 57.7 | 53.2 | +0.284 | −0.001 |
| HbA1c | 8.31 | 8.11 | +0.185 | +0.003 |

### Cohort attrition

| Cohort | Entry events | After T2DM rule | After metformin rule | Final |
|---|---:|---:|---:|---:|
| SGLT2 new users | 6,008 | 5,252 | 4,271 | 4,271 |
| Sulfonylurea new users | 6,385 | 5,626 | 4,574 | 4,574 |
| HF hospitalisation | 2,815 | — | — | 981 |

The outcome cohort drops 65% of entry events because most heart-failure
condition records are outpatient mentions, not hospitalisations. The new-user
exclusion drops nobody, because the generator never gives one person both drugs
— an honest limitation of the synthetic data, not evidence the rule works.

## What's real vs synthetic

**Real.** The CDM schema is OMOP v5.4 with the specification's column names and
types, in SQLite with real indexes. The cohort definitions in `cohorts/` are
ATLAS-shaped Circe JSON, and `circe.py` is a genuine interpreter for a declared
subset of that grammar — concept sets with `includeDescendants` resolved through
`concept_ancestor`, primary criteria with observation windows, inclusion rules
with time windows and occurrence counts, demographic criteria, and end
strategies. Covariate construction, the propensity model, matching, IPTW,
stratification, and every diagnostic are real implementations, and every number
above was produced by `scripts/run_study.py`.

**Synthetic.** The patient data. `simulate.py` writes a population into the CDM
with a confounded treatment assignment and **both potential outcomes drawn for
every person**, so the true average effect is known. That is the point of using
synthetic data here rather than a convenience: it is the only way to report a
measured bias.

**Authored but not executed.** `R/RunStudy.R` holds the genuine OHDSI R
implementation — CohortGenerator, CohortDiagnostics, CohortMethod,
FeatureExtraction, Cyclops. R is not available in the environment this was built
in, so that file has never been run and **no number in this README comes from
it**. It is committed so the mapping between the Python mirror and the real
stack is inspectable.

## The Circe subset, exactly

`circe.py` implements what the three cohort definitions use, and **raises
`UnsupportedCirceFeature` on anything else**. That choice matters: a cohort
definition that silently ignores a criterion produces a plausible cohort that is
the wrong cohort, which is the worst failure available here.

| Element | Supported |
|---|---|
| Concept sets | `includeDescendants`, `isExcluded`, `includeMapped: false` |
| Primary criteria | `DrugExposure`, `ConditionOccurrence`, `VisitOccurrence` |
| Limits | `First`, `All` |
| Observation window | `PriorDays`, `PostDays` |
| Inclusion rules | `Type: "ALL"` groups only |
| Start windows | `Days` + `Coeff`, unbounded when `Days` absent |
| Occurrence | at least, at most, exactly |
| Demographics | `Age` with `gte` / `lte` / `eq` |
| End strategy | `DateOffset` from `StartDate` |

Not supported, and raising: `CensoringCriteria`, nested `Groups`, `ANY`
group types, `includeMapped: true`, and every other domain.

## Two bugs worth reading about

**The outcome cohort was losing a third of its outcomes.** It used
`PrimaryCriteriaLimit: "First"`, so for anyone with *baseline* heart failure the
index event was their comorbidity record, not the hospitalisation. The
inpatient-visit rule then dropped that record, and the person's real outcome
disappeared. The cohort looked fine — 666 subjects, no error. Switching to
`"All"`, which is what a recurrent outcome requires, gave 981. A third of all
outcomes were missing, and they were missing *differentially*: only from people
with prior heart failure, who are exactly the people at highest risk.
`tests/test_study.py::test_all_limit_keeps_repeat_outcomes_that_first_would_lose`
pins it.

**An inclusion rule grew a cohort from 886 to 3,000.** While refactoring the
interpreter from one-index-per-person to episodes, the inner loop's
`events = _events_for_criterion(...)` shadowed the outer `events` holding the
cohort. A filter made the cohort larger, which is arithmetically impossible, and
nothing raised.
`test_inclusion_rules_only_ever_remove_subjects` now asserts monotonicity at
every step.

A third, smaller: the generator originally wrote metformin as one long exposure
row, and Circe matches on `drug_exposure_start_date` unless `UseEventEnd` is
set, so everyone who started therapy more than 365 days before index failed the
metformin rule — 58% of the cohort, for a reason that was a data-modelling error
rather than a cohort-definition error. Real dispensing data is one row per fill,
and the generator now writes it that way.

## Running against a real OMOP instance

```python
from omopstudy.loaders import OmopConnection

cdm = OmopConnection(
    url="postgresql+psycopg://user@host:5432/ohdsi",
    cdm_schema="cdm_synpuf_v5",
    results_schema="results_synpuf",
)
conn = cdm.connect()     # validates every required table, or raises
```

`connect()` **raises rather than falling back to synthetic data**, and
`validate()` checks each required table exists and is non-empty — an empty
`concept_ancestor` in particular makes every `includeDescendants` resolve to a
single concept, which yields a small cohort rather than an error.

Three things will differ on a real instance, in order of how much they matter:

1. **The vocabulary is real.** `includeDescendants` on the SGLT2 ingredient will
   resolve to every branded and combination product rather than the one concept
   in the stub. Cohorts get larger and more heterogeneous. **The counts here are
   not a prediction of counts elsewhere.**
2. **Codesets must become joins.** Resolved concept lists run to thousands of
   ids; inlining them into `IN (...)` hits statement-size limits.
   `materialise_codeset` writes a temp table instead.
3. **Data quality is not guaranteed.** Achilles and the Data Quality Dashboard
   exist for this; this package does not reimplement them.

Eunomia, the usual OHDSI test database, is an R package and is not importable
from Python. `load_eunomia()` says so and raises rather than pretending.

## Known limitations

- **No empirical calibration.** A real LEGEND-style study runs 50–100 negative
  control outcomes and calibrates the p-value and CI against the empirical null.
  The synthetic CDM has no negative controls to run it on. This is the largest
  gap, and `R/RunStudy.R` sketches the step.
- **The propensity model is correctly specified**, because the generator's
  treatment assignment is logistic in the same covariates the model uses. That
  flatters all three adjusted methods. Under misspecification the ordering would
  change and the doubly robust estimators that are absent here would start to
  matter.
- **Nine declared covariates, not large-scale.** FeatureExtraction builds
  thousands by enumerating the vocabulary; that is a better default on real data
  where the modeller does not get to choose the confounders.
- Binary one-year risk only. No survival analysis, no competing risk of death,
  no time-varying exposure.
- One data-generating process. Which adjustment wins is specific to it.

## Layout

```
cohorts/                  ATLAS-shaped Circe JSON, consumed unchanged
  sglt2_new_users.json
  sulfonylurea_new_users.json
  hf_hospitalisation.json
src/omopstudy/
  cdm.py                  OMOP v5.4 DDL, concepts, vocabulary stub
  simulate.py             population generator + causal ground truth
  circe.py                cohort-JSON interpreter for a declared subset
  covariates.py           baseline covariates, strictly pre-index
  estimation.py           crude, PS matching, IPTW, PS stratification
  diagnostics.py          CohortDiagnostics-style reports
  loaders.py              real-instance connection, no synthetic fallback
R/RunStudy.R              the OHDSI R implementation — authored, NOT executed
scripts/run_study.py      whole study end to end
results/                  every table above, regenerated on each run
tests/                    23 tests, including two pinned regressions
```

MIT licensed.

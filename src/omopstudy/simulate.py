"""Synthetic CDM population with a known causal truth.

The study question is a real and still-contested one: among people with type 2
diabetes established on metformin, does initiating an **SGLT2 inhibitor** rather
than a **sulfonylurea** change the one-year risk of hospitalisation for heart
failure? This is the shape of an OHDSI LEGEND-style comparative cohort study,
and it is a good test case because the confounding runs the wrong way — SGLT2
inhibitors are preferentially prescribed to patients who already have
cardiovascular and renal disease, which are the strongest predictors of the
outcome. A crude comparison should therefore make the better drug look worse.

**Where the truth comes from.** Both potential outcomes are drawn for every
person, under SGLT2 and under sulfonylurea, before treatment is assigned. The
true average treatment effect is the mean difference between them over the whole
eligible population, computed by the generator and never by the analysis. That
is what makes a measured bias meaningful: the analysis is scored, not inspected.

The generator writes into the CDM tables rather than returning a frame, so the
cohort definition and the covariate extraction have to work through real SQL on
a real schema. Shortcutting that would make the package untestable against the
thing it claims to run on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
import sqlite3

import numpy as np

from . import cdm

STUDY_START = date(2014, 1, 1)
STUDY_END = date(2021, 12, 31)


@dataclass
class GeneratorConfig:
    n_persons: int = 20_000
    seed: int = 20241229

    # True effect, on the risk-difference scale, of SGLT2 vs sulfonylurea on
    # one-year heart-failure hospitalisation. Negative = SGLT2 protective.
    true_risk_difference: float = -0.020

    # How strongly cardiorenal disease pushes toward SGLT2. This is the
    # confounding, and it is set to run against the true effect.
    confounding_strength: float = 1.1

    baseline_hf_risk: float = 0.045
    prop_initiating_second_line: float = 0.62
    seconds_per_year: int = 365

    # Not everyone who starts one of these drugs qualifies for the study. Some
    # have no recorded type 2 diabetes (type 1 diabetics, and SGLT2 inhibitors
    # increasingly prescribed for heart failure or CKD without diabetes); some
    # have no metformin history (intolerance, contraindication, or care that
    # started elsewhere). Without these, every inclusion rule drops nobody and
    # the attrition table proves only that the rules parsed.
    prop_with_recorded_t2dm: float = 0.88
    prop_with_metformin_history: float = 0.82

    covariate_names: tuple[str, ...] = field(
        default=(
            "age",
            "is_male",
            "prior_heart_failure",
            "prior_ckd",
            "prior_mi",
            "hypertension",
            "obesity",
            "hba1c",
            "egfr",
        )
    )


@dataclass
class GroundTruth:
    """What the generator knows and the analysis must recover."""

    true_risk_difference: float
    true_risk_sglt2: float
    true_risk_sulfonylurea: float
    n_eligible: int
    crude_risk_difference: float
    confounding_bias: float


def _iso(d: date) -> str:
    return d.isoformat()


def generate(conn: sqlite3.Connection, config: GeneratorConfig | None = None) -> GroundTruth:
    """Populate a CDM database and return the causal truth.

    The order matters: covariates are drawn first, then treatment as a function
    of covariates, then outcomes as a function of covariates *and* treatment.
    The potential outcomes are drawn from the same latent uniform for both arms,
    so the contrast is a genuine within-person counterfactual rather than two
    independent coin flips, which would add noise to the truth itself.
    """
    config = config or GeneratorConfig()
    rng = np.random.default_rng(config.seed)
    n = config.n_persons

    # --- demographics -----------------------------------------------------
    year_of_birth = rng.integers(1935, 1990, n)
    is_male = rng.binomial(1, 0.52, n)
    gender_concept = np.where(is_male == 1, cdm.GENDER_MALE, cdm.GENDER_FEMALE)

    # Index date: when second-line therapy starts. Spread across the study
    # window so time-at-risk and calendar-time diagnostics have something to
    # show.
    index_offset_days = rng.integers(400, (STUDY_END - STUDY_START).days - 400, n)
    index_dates = [STUDY_START + timedelta(days=int(d)) for d in index_offset_days]
    age = np.array([idx.year - int(yob) for idx, yob in zip(index_dates, year_of_birth)])

    # --- baseline comorbidity --------------------------------------------
    # Correlated with age, as they are in reality.
    age_z = (age - age.mean()) / age.std()
    prior_ckd = rng.binomial(1, 1 / (1 + np.exp(-(-2.2 + 0.55 * age_z))), n)
    prior_hf = rng.binomial(1, 1 / (1 + np.exp(-(-2.6 + 0.60 * age_z + 0.9 * prior_ckd))), n)
    prior_mi = rng.binomial(1, 1 / (1 + np.exp(-(-2.8 + 0.45 * age_z + 0.6 * prior_hf))), n)
    hypertension = rng.binomial(1, 1 / (1 + np.exp(-(-0.4 + 0.5 * age_z + 0.7 * prior_ckd))), n)
    obesity = rng.binomial(1, 0.38, n)

    hba1c = np.clip(rng.normal(8.1, 1.1, n) + 0.25 * obesity, 5.5, 14.0)
    egfr = np.clip(rng.normal(82, 20, n) - 22 * prior_ckd - 6 * age_z, 12, 140)

    # --- treatment assignment, confounded ---------------------------------
    # Cardiorenal disease pushes toward SGLT2. This is channelling by
    # indication and it is the whole reason adjustment is needed.
    logit_sglt2 = (
        -0.35
        + config.confounding_strength * (0.85 * prior_hf + 0.75 * prior_ckd + 0.40 * prior_mi)
        + 0.20 * obesity
        + 0.18 * (hba1c - 8.0)
        - 0.012 * (egfr - 80)
        + 0.10 * age_z
    )
    p_sglt2 = 1 / (1 + np.exp(-logit_sglt2))
    treatment = rng.binomial(1, p_sglt2, n)  # 1 = SGLT2, 0 = sulfonylurea

    # --- potential outcomes, drawn before treatment is looked at ----------
    logit_baseline = (
        np.log(config.baseline_hf_risk / (1 - config.baseline_hf_risk))
        + 1.35 * prior_hf
        + 0.80 * prior_ckd
        + 0.70 * prior_mi
        + 0.30 * hypertension
        + 0.40 * age_z
        + 0.10 * (hba1c - 8.0)
        - 0.008 * (egfr - 80)
    )
    risk_sulfonylurea = 1 / (1 + np.exp(-logit_baseline))

    # A constant risk difference on the probability scale, clipped to stay a
    # valid probability. Specified on the RD scale rather than as an odds ratio
    # because the RD is what the analysis estimates, and an odds ratio is not
    # collapsible: validating an RD estimator against an OR from the generator
    # is a standard way to conclude a correct estimator is biased.
    risk_sglt2 = np.clip(risk_sulfonylurea + config.true_risk_difference, 0.001, 0.95)

    latent = rng.uniform(0, 1, n)
    outcome_if_sglt2 = (latent < risk_sglt2).astype(int)
    outcome_if_sulfonylurea = (latent < risk_sulfonylurea).astype(int)
    observed_outcome = np.where(treatment == 1, outcome_if_sglt2, outcome_if_sulfonylurea)

    # Not everyone progresses to second-line therapy. Those who do not never
    # enter the cohort, which gives the attrition table something real to count.
    initiates = rng.binomial(1, config.prop_initiating_second_line, n)

    # Eligibility is drawn independently of treatment and of the outcome, so
    # restricting to it changes the population but introduces no selection
    # bias. If it were drawn from the covariates the truth below would still be
    # correct, because the truth is computed over the *same* restricted set —
    # but the crude/adjusted contrast would then confound two things at once.
    has_t2dm = rng.binomial(1, config.prop_with_recorded_t2dm, n)
    has_metformin = rng.binomial(1, config.prop_with_metformin_history, n)

    # --- write the CDM ----------------------------------------------------
    _write_persons(conn, n, gender_concept, year_of_birth)
    _write_observation_periods(conn, n, index_dates, rng)
    _write_t2dm_and_metformin(conn, n, index_dates, rng, has_t2dm, has_metformin)
    _write_comorbidities(conn, n, index_dates, prior_hf, prior_ckd, prior_mi, hypertension, obesity, rng)
    _write_measurements(conn, n, index_dates, hba1c, egfr, rng)
    _write_second_line(conn, n, index_dates, treatment, initiates)
    _write_outcomes(conn, n, index_dates, observed_outcome, initiates, rng, config)
    conn.commit()

    # --- truth, over the population that actually enters the study --------
    # This mask must mirror the cohort definition's inclusion rules. If the
    # analysis restricts to metformin-experienced people and the truth is
    # computed over everyone, the measured "bias" is partly a difference of
    # estimand and the comparison is meaningless.
    eligible = (initiates == 1) & (has_t2dm == 1) & (has_metformin == 1)
    true_rd = float((outcome_if_sglt2[eligible] - outcome_if_sulfonylurea[eligible]).mean())
    crude_rd = float(
        observed_outcome[eligible & (treatment == 1)].mean()
        - observed_outcome[eligible & (treatment == 0)].mean()
    )
    return GroundTruth(
        true_risk_difference=true_rd,
        true_risk_sglt2=float(outcome_if_sglt2[eligible].mean()),
        true_risk_sulfonylurea=float(outcome_if_sulfonylurea[eligible].mean()),
        n_eligible=int(eligible.sum()),
        crude_risk_difference=crude_rd,
        confounding_bias=crude_rd - true_rd,
    )


# ---------------------------------------------------------------------------
# CDM writers
# ---------------------------------------------------------------------------


def _write_persons(conn, n, gender_concept, year_of_birth) -> None:
    conn.executemany(
        "INSERT INTO person (person_id, gender_concept_id, year_of_birth, race_concept_id, "
        "ethnicity_concept_id) VALUES (?, ?, ?, 0, 0)",
        [(i + 1, int(g), int(y)) for i, (g, y) in enumerate(zip(gender_concept, year_of_birth))],
    )


def _write_observation_periods(conn, n, index_dates, rng) -> None:
    """Observation must start well before index, or the prior-history rule
    would exclude everybody for a reason that is an artefact of the generator."""
    lookback = rng.integers(400, 1200, n)
    followup = rng.integers(380, 1400, n)
    rows = []
    for i in range(n):
        start = index_dates[i] - timedelta(days=int(lookback[i]))
        end = min(index_dates[i] + timedelta(days=int(followup[i])), STUDY_END)
        rows.append((i + 1, i + 1, _iso(start), _iso(end), cdm.TYPE_PERIOD))
    conn.executemany("INSERT INTO observation_period VALUES (?, ?, ?, ?, ?)", rows)


def _write_t2dm_and_metformin(conn, n, index_dates, rng, has_t2dm, has_metformin) -> None:
    """T2DM diagnosis and metformin history, for those who have them."""
    cond_rows, drug_rows, visit_rows = [], [], []
    for i in range(n):
        if has_t2dm[i]:
            dx = index_dates[i] - timedelta(days=int(rng.integers(200, 900)))
            cond_rows.append((i + 1, cdm.T2DM, _iso(dx), cdm.TYPE_EHR))

        visit_rows.append(
            (i + 1, cdm.VISIT_OUTPATIENT, _iso(index_dates[i]), _iso(index_dates[i]), cdm.TYPE_EHR)
        )

        if not has_metformin[i]:
            continue

        # One drug_exposure row per dispensing, which is what a real claims or
        # EHR feed contains. Writing a single long row instead would have been
        # simpler and would have broken the metformin inclusion rule for
        # everyone whose therapy started more than 365 days before index:
        # Circe matches on drug_exposure_start_date unless UseEventEnd is set,
        # so one long era looks like a single old event rather than ongoing
        # therapy. That is a data-modelling error, not a cohort-definition
        # error, and it is an easy one to mistake for the latter.
        first_fill = index_dates[i] - timedelta(days=int(rng.integers(120, 700)))
        fill = first_fill
        last_fill = index_dates[i] + timedelta(days=int(rng.integers(0, 300)))
        while fill <= last_fill:
            drug_rows.append(
                (i + 1, cdm.METFORMIN, _iso(fill), _iso(fill + timedelta(days=90)), cdm.TYPE_EHR, 90)
            )
            fill = fill + timedelta(days=90)

    conn.executemany(
        "INSERT INTO condition_occurrence (person_id, condition_concept_id, condition_start_date, "
        "condition_type_concept_id) VALUES (?, ?, ?, ?)",
        cond_rows,
    )
    conn.executemany(
        "INSERT INTO drug_exposure (person_id, drug_concept_id, drug_exposure_start_date, "
        "drug_exposure_end_date, drug_type_concept_id, days_supply) VALUES (?, ?, ?, ?, ?, ?)",
        drug_rows,
    )
    conn.executemany(
        "INSERT INTO visit_occurrence (person_id, visit_concept_id, visit_start_date, "
        "visit_end_date, visit_type_concept_id) VALUES (?, ?, ?, ?, ?)",
        visit_rows,
    )


def _write_comorbidities(conn, n, index_dates, hf, ckd, mi, htn, obesity, rng) -> None:
    rows = []
    for i in range(n):
        for flag, concept in (
            (hf[i], cdm.HEART_FAILURE),
            (ckd[i], cdm.CKD),
            (mi[i], cdm.MI),
            (htn[i], cdm.HYPERTENSION),
            (obesity[i], cdm.OBESITY),
        ):
            if flag:
                when = index_dates[i] - timedelta(days=int(rng.integers(30, 900)))
                rows.append((i + 1, int(concept), _iso(when), cdm.TYPE_EHR))
    conn.executemany(
        "INSERT INTO condition_occurrence (person_id, condition_concept_id, condition_start_date, "
        "condition_type_concept_id) VALUES (?, ?, ?, ?)",
        rows,
    )


def _write_measurements(conn, n, index_dates, hba1c, egfr, rng) -> None:
    rows = []
    for i in range(n):
        when = index_dates[i] - timedelta(days=int(rng.integers(1, 90)))
        rows.append((i + 1, cdm.HBA1C, _iso(when), cdm.TYPE_EHR, float(hba1c[i])))
        rows.append((i + 1, cdm.EGFR, _iso(when), cdm.TYPE_EHR, float(egfr[i])))
    conn.executemany(
        "INSERT INTO measurement (person_id, measurement_concept_id, measurement_date, "
        "measurement_type_concept_id, value_as_number) VALUES (?, ?, ?, ?, ?)",
        rows,
    )


def _write_second_line(conn, n, index_dates, treatment, initiates) -> None:
    rows = []
    for i in range(n):
        if not initiates[i]:
            continue
        concept = cdm.SGLT2 if treatment[i] == 1 else cdm.SULFONYLUREA
        start = index_dates[i]
        rows.append(
            (i + 1, int(concept), _iso(start), _iso(start + timedelta(days=90)), cdm.TYPE_EHR, 90)
        )
    conn.executemany(
        "INSERT INTO drug_exposure (person_id, drug_concept_id, drug_exposure_start_date, "
        "drug_exposure_end_date, drug_type_concept_id, days_supply) VALUES (?, ?, ?, ?, ?, ?)",
        rows,
    )


def _write_outcomes(conn, n, index_dates, outcome, initiates, rng, config) -> None:
    """Heart failure hospitalisation, written as an inpatient visit plus a
    condition record — which is how a real HF hospitalisation phenotype is
    defined, and why the outcome cohort has to join the two tables."""
    visit_rows, cond_rows = [], []
    for i in range(n):
        if not (initiates[i] and outcome[i]):
            continue
        day = int(rng.integers(1, config.seconds_per_year))
        when = index_dates[i] + timedelta(days=day)
        visit_rows.append(
            (i + 1, cdm.VISIT_INPATIENT, _iso(when), _iso(when + timedelta(days=4)), cdm.TYPE_EHR)
        )
        cond_rows.append((i + 1, cdm.HEART_FAILURE, _iso(when), cdm.TYPE_EHR))
    conn.executemany(
        "INSERT INTO visit_occurrence (person_id, visit_concept_id, visit_start_date, "
        "visit_end_date, visit_type_concept_id) VALUES (?, ?, ?, ?, ?)",
        visit_rows,
    )
    conn.executemany(
        "INSERT INTO condition_occurrence (person_id, condition_concept_id, condition_start_date, "
        "condition_type_concept_id) VALUES (?, ?, ?, ?)",
        cond_rows,
    )


def build_database(path=None, config: GeneratorConfig | None = None):
    """Create, populate, and return ``(connection, ground_truth)``."""
    conn = cdm.connect(path)
    cdm.create_schema(conn)
    cdm.load_vocabulary_stub(conn)
    truth = generate(conn, config)
    return conn, truth

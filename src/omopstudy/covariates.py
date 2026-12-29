"""Baseline covariate construction from the CDM.

FeatureExtraction, the OHDSI package this mirrors, builds thousands of binary
covariates by enumerating every concept observed in a lookback window. That is
the right default for large-scale propensity models, where the modeller does not
get to choose which confounders matter. This module builds the same *kind* of
covariate — concept presence in a window relative to index, plus demographics
and the most recent lab value — but over a declared concept list rather than the
whole vocabulary, because the synthetic CDM only contains concepts the generator
wrote and enumerating them would just rediscover that list.

**Every covariate is measured strictly before the index date.** Anything
measured on or after index is a potential consequence of treatment, and
adjusting for it would block part of the causal path or open a collider path.
The window is ``[index - lookback_days, index - 1]``, and the upper bound is
exclusive of the index date itself — the off-by-one that would include
same-day records is the easiest way to leak treatment into the covariates.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import cdm

DEFAULT_LOOKBACK_DAYS = 365

CONDITION_COVARIATES = {
    "prior_heart_failure": cdm.HEART_FAILURE,
    "prior_ckd": cdm.CKD,
    "prior_mi": cdm.MI,
    "hypertension": cdm.HYPERTENSION,
    "obesity": cdm.OBESITY,
}

MEASUREMENT_COVARIATES = {
    "hba1c": cdm.HBA1C,
    "egfr": cdm.EGFR,
}

COVARIATE_NAMES = ["age", "is_male", *CONDITION_COVARIATES, *MEASUREMENT_COVARIATES]


@dataclass
class CovariateSpec:
    lookback_days: int = DEFAULT_LOOKBACK_DAYS
    condition_lookback_days: int = 99999  # "any time prior", as ATLAS writes it


def build(
    conn: sqlite3.Connection,
    index_dates: dict[int, str],
    spec: CovariateSpec | None = None,
) -> pd.DataFrame:
    """One row per subject, columns = ``COVARIATE_NAMES``."""
    spec = spec or CovariateSpec()
    subjects = sorted(index_dates)
    frame = pd.DataFrame({"person_id": subjects})
    frame["index_date"] = [index_dates[s] for s in subjects]

    demographics = pd.read_sql_query(
        "SELECT person_id, gender_concept_id, year_of_birth FROM person", conn
    )
    frame = frame.merge(demographics, on="person_id", how="left")
    frame["age"] = frame["index_date"].str.slice(0, 4).astype(int) - frame["year_of_birth"]
    frame["is_male"] = (frame["gender_concept_id"] == cdm.GENDER_MALE).astype(int)

    for name, concept_id in CONDITION_COVARIATES.items():
        frame[name] = _condition_flag(conn, frame, concept_id, spec.condition_lookback_days)

    for name, concept_id in MEASUREMENT_COVARIATES.items():
        frame[name] = _last_measurement(conn, frame, concept_id, spec.lookback_days)

    return frame.drop(columns=["gender_concept_id", "year_of_birth"])


def _condition_flag(
    conn: sqlite3.Connection, frame: pd.DataFrame, concept_id: int, lookback_days: int
) -> np.ndarray:
    events = pd.read_sql_query(
        "SELECT person_id, condition_start_date AS d FROM condition_occurrence "
        "WHERE condition_concept_id = ?",
        conn,
        params=(concept_id,),
    )
    return _flag_in_window(frame, events, lookback_days)


def _flag_in_window(frame: pd.DataFrame, events: pd.DataFrame, lookback_days: int) -> np.ndarray:
    if events.empty:
        return np.zeros(len(frame), dtype=int)
    merged = frame[["person_id", "index_date"]].merge(events, on="person_id", how="left")
    index_dt = pd.to_datetime(merged["index_date"])
    event_dt = pd.to_datetime(merged["d"])
    # Strictly before index. The index date itself is excluded: a diagnosis
    # recorded on the day therapy starts may well be the reason it started, but
    # it may equally be recorded after the prescription in the same encounter,
    # and nothing in the CDM distinguishes the two.
    within = (event_dt < index_dt) & (event_dt >= index_dt - pd.Timedelta(int(lookback_days), "D"))
    merged["hit"] = within.fillna(False).astype(int)
    per_person = merged.groupby("person_id", sort=False)["hit"].max()
    return frame["person_id"].map(per_person).fillna(0).astype(int).to_numpy()


def _last_measurement(
    conn: sqlite3.Connection, frame: pd.DataFrame, concept_id: int, lookback_days: int
) -> np.ndarray:
    """Most recent value in the window; cohort median where absent.

    Median imputation is a deliberate simplification and it is not free: it
    shrinks the covariate's variance and therefore its ability to adjust. It is
    acceptable here only because the generator records a value for everyone, so
    the imputation path is effectively unused. On real data this is the line to
    replace first.
    """
    events = pd.read_sql_query(
        "SELECT person_id, measurement_date AS d, value_as_number AS v FROM measurement "
        "WHERE measurement_concept_id = ?",
        conn,
        params=(concept_id,),
    )
    if events.empty:
        return np.zeros(len(frame))

    merged = frame[["person_id", "index_date"]].merge(events, on="person_id", how="left")
    index_dt = pd.to_datetime(merged["index_date"])
    event_dt = pd.to_datetime(merged["d"])
    within = (event_dt < index_dt) & (event_dt >= index_dt - pd.Timedelta(int(lookback_days), "D"))
    merged = merged[within.fillna(False)]
    if merged.empty:
        return np.zeros(len(frame))

    latest = merged.sort_values("d").groupby("person_id", sort=False)["v"].last()
    values = frame["person_id"].map(latest)
    return values.fillna(values.median()).to_numpy()


def standardised_differences(
    frame: pd.DataFrame, treatment: np.ndarray, weights: np.ndarray | None = None
) -> pd.DataFrame:
    """Standardised mean difference per covariate, optionally weighted.

    The denominator is the *unweighted* pooled standard deviation in both the
    before and after tables. That is the Austin convention and it matters: using
    the weighted SD after adjustment lets a method that inflates variance appear
    to improve balance, because the same mean difference is divided by a larger
    number. Balance would then improve on paper while the estimate got worse.
    """
    rows = []
    for name in COVARIATE_NAMES:
        x = frame[name].to_numpy(dtype=float)
        treated, control = x[treatment == 1], x[treatment == 0]
        pooled_sd = np.sqrt((treated.var(ddof=1) + control.var(ddof=1)) / 2)
        if pooled_sd == 0:
            rows.append({"covariate": name, "smd": 0.0})
            continue
        if weights is None:
            diff = treated.mean() - control.mean()
        else:
            w1, w0 = weights[treatment == 1], weights[treatment == 0]
            diff = np.average(treated, weights=w1) - np.average(control, weights=w0)
        rows.append({"covariate": name, "smd": float(diff / pooled_sd)})
    return pd.DataFrame(rows)

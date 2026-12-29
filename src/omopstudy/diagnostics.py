"""CohortDiagnostics-style reporting.

CohortDiagnostics exists because a cohort definition that runs without error is
not the same as a cohort definition that selected the people it was meant to.
These reports are what a study diagnostic review actually looks at before any
effect estimate is believed:

- **Cohort counts** — subjects and episodes, which differ whenever a definition
  allows repeat entries.
- **Inclusion-rule attrition** — how many people each rule removed, in order.
  A rule that removes nobody is usually a rule that is not working.
- **Index-date distribution** — calendar time, which catches a cohort that only
  exists after a coding system changed.
- **Covariate prevalence** — before and after adjustment, with standardised
  differences.
- **Time at risk** — observed follow-up against the intended window, which is
  where censoring quietly eats a study.

Every table is returned as a DataFrame and written to ``results/`` as CSV, so
the numbers in the README are generated rather than typed.
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from .circe import CohortResult
from .covariates import COVARIATE_NAMES


def cohort_counts(cohorts: dict[str, CohortResult]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "cohort": name,
                "cohort_definition_id": result.cohort_definition_id,
                "entry_events": result.initial_count,
                "episodes": result.final_count,
                "subjects": result.n_subjects,
            }
            for name, result in cohorts.items()
        ]
    )


def attrition_table(cohorts: dict[str, CohortResult]) -> pd.DataFrame:
    rows = []
    for name, result in cohorts.items():
        rows.append(
            {
                "cohort": name,
                "step": 0,
                "rule": "Entry events (primary criteria)",
                "remaining": result.initial_count,
                "dropped": 0,
                "pct_remaining": 100.0,
            }
        )
        for i, rule in enumerate(result.attrition, start=1):
            rows.append(
                {
                    "cohort": name,
                    "step": i,
                    "rule": rule.name,
                    "remaining": rule.remaining,
                    "dropped": rule.dropped,
                    "pct_remaining": round(
                        100.0 * rule.remaining / result.initial_count, 2
                    )
                    if result.initial_count
                    else 0.0,
                }
            )
    return pd.DataFrame(rows)


def index_date_distribution(cohorts: dict[str, CohortResult]) -> pd.DataFrame:
    rows = []
    for name, result in cohorts.items():
        if not result.episodes:
            continue
        years = pd.Series([start[:4] for _, start in result.episodes])
        counts = years.value_counts().sort_index()
        for year, count in counts.items():
            rows.append({"cohort": name, "index_year": year, "episodes": int(count)})
    return pd.DataFrame(rows)


def covariate_prevalence(
    frame: pd.DataFrame, balance_before: pd.DataFrame, balance_after: pd.DataFrame
) -> pd.DataFrame:
    """Mean of each covariate by arm, with SMD before and after adjustment."""
    treated = frame[frame["treatment"] == 1]
    comparator = frame[frame["treatment"] == 0]
    before = balance_before.set_index("covariate")["smd"]
    after = balance_after.set_index("covariate")["smd"]
    rows = []
    for name in COVARIATE_NAMES:
        rows.append(
            {
                "covariate": name,
                "mean_treated": round(float(treated[name].mean()), 4),
                "mean_comparator": round(float(comparator[name].mean()), 4),
                "smd_before": round(float(before.get(name, np.nan)), 4),
                "smd_after": round(float(after.get(name, np.nan)), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("smd_before", key=abs, ascending=False)


def time_at_risk(conn: sqlite3.Connection, frame: pd.DataFrame, window_end: int) -> pd.DataFrame:
    """Observed follow-up against the intended time-at-risk window.

    Follow-up is truncated at the end of the observation period, so a cohort
    with short observation periods silently gets less time at risk than the
    protocol says. Reporting the realised distribution is the only way that
    surfaces.
    """
    periods = pd.read_sql_query(
        "SELECT person_id, observation_period_end_date AS obs_end FROM observation_period", conn
    )
    merged = frame[["person_id", "index_date", "treatment", "outcome"]].merge(
        periods, on="person_id", how="left"
    )
    index_dt = pd.to_datetime(merged["index_date"])
    obs_end = pd.to_datetime(merged["obs_end"])
    intended_end = index_dt + pd.Timedelta(int(window_end), "D")
    realised_end = pd.concat([obs_end, intended_end], axis=1).min(axis=1)
    merged["days_observed"] = (realised_end - index_dt).dt.days.clip(lower=0)
    merged["truncated"] = (obs_end < intended_end).astype(int)

    rows = []
    for arm, label in ((1, "treated"), (0, "comparator")):
        part = merged[merged["treatment"] == arm]
        rows.append(
            {
                "arm": label,
                "n": len(part),
                "intended_days": window_end,
                "mean_days_observed": round(float(part["days_observed"].mean()), 1),
                "median_days_observed": float(part["days_observed"].median()),
                "pct_truncated_by_obs_end": round(100.0 * float(part["truncated"].mean()), 2),
                "outcomes": int(part["outcome"].sum()),
                "incidence_per_1000_py": round(
                    1000.0 * part["outcome"].sum() / (part["days_observed"].sum() / 365.25), 2
                ),
            }
        )
    return pd.DataFrame(rows)


def propensity_overlap(ps: np.ndarray, treatment: np.ndarray, bins: int = 20) -> pd.DataFrame:
    """Binned PS distribution by arm — the overlap plot, as a table."""
    edges = np.linspace(0, 1, bins + 1)
    treated_hist, _ = np.histogram(ps[treatment == 1], bins=edges)
    control_hist, _ = np.histogram(ps[treatment == 0], bins=edges)
    return pd.DataFrame(
        {
            "ps_bin_low": edges[:-1].round(3),
            "ps_bin_high": edges[1:].round(3),
            "n_treated": treated_hist,
            "n_comparator": control_hist,
        }
    )


def diagnostics_summary(
    cohorts: dict[str, CohortResult], frame: pd.DataFrame, result, equipoise: dict
) -> pd.DataFrame:
    """The pass/fail checks a study diagnostic review runs before unblinding."""
    max_smd_before = float(result.balance_before["smd"].abs().max())
    max_smd_after = float(result.balance_after["smd"].abs().max())
    n_outcomes = int(frame["outcome"].sum())
    checks = [
        {
            "check": "Cohorts are mutually exclusive",
            "value": frame.attrs.get("n_dropped_overlap", 0),
            "threshold": "0 shared subjects",
            "pass": frame.attrs.get("n_dropped_overlap", 0) == 0,
        },
        {
            "check": "Minimum outcome count",
            "value": n_outcomes,
            "threshold": ">= 100",
            "pass": n_outcomes >= 100,
        },
        {
            "check": "Covariate balance after adjustment (max |SMD|)",
            "value": round(max_smd_after, 4),
            "threshold": "< 0.1",
            "pass": max_smd_after < 0.1,
        },
        {
            "check": "Clinical equipoise (preference score 0.3-0.7)",
            "value": round(equipoise["proportion_in_equipoise"], 4),
            "threshold": ">= 0.5",
            "pass": equipoise["proportion_in_equipoise"] >= 0.5,
        },
        {
            "check": "Imbalance existed before adjustment (max |SMD|)",
            "value": round(max_smd_before, 4),
            "threshold": "> 0.1 (else adjustment is untested)",
            "pass": max_smd_before > 0.1,
        },
    ]
    return pd.DataFrame(checks)

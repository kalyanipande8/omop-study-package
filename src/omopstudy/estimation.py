"""Comparative cohort estimation: the CohortMethod step, in Python.

Assembles the two exposure cohorts into one analysis frame, attaches the
outcome within a declared time-at-risk window, fits a propensity model, and
estimates the one-year risk difference four ways: crude, PS-matched, IPTW, and
PS-stratified. All four are reported, because the gap between them is the
finding — a single adjusted number says nothing about whether adjustment did
anything.

``time_at_risk`` is ``[index + 1, index + 365]``. The lower bound excludes the
index date itself: an outcome recorded on the day therapy starts cannot have
been caused by it, and including it is a small but real source of bias toward
the drug that is started *after* the event.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .covariates import COVARIATE_NAMES, standardised_differences

TIME_AT_RISK_START = 1
TIME_AT_RISK_END = 365


@dataclass
class Estimate:
    method: str
    risk_treated: float
    risk_comparator: float
    risk_difference: float
    se: float
    ci_low: float
    ci_high: float
    n_treated: float
    n_comparator: float
    note: str = ""


@dataclass
class StudyResult:
    estimates: list[Estimate]
    propensity: np.ndarray
    treatment: np.ndarray
    balance_before: pd.DataFrame
    balance_after: pd.DataFrame
    equipoise: dict[str, float]
    analysis_frame: pd.DataFrame = field(repr=False, default=None)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([e.__dict__ for e in self.estimates])


def assemble(
    conn,
    treated_cohort,
    comparator_cohort,
    outcome_cohort,
    covariate_frame_treated: pd.DataFrame,
    covariate_frame_comparator: pd.DataFrame,
) -> pd.DataFrame:
    """One row per subject, with exposure, covariates, and the outcome flag.

    A subject appearing in both exposure cohorts is dropped. With a strict
    new-user design that should be impossible, but asserting it instead of
    checking it would mean a definition change that breaks mutual exclusivity
    is silently absorbed as a doubled person.
    """
    treated = covariate_frame_treated.copy()
    treated["treatment"] = 1
    comparator = covariate_frame_comparator.copy()
    comparator["treatment"] = 0
    frame = pd.concat([treated, comparator], ignore_index=True)

    overlap = frame["person_id"].duplicated(keep=False)
    n_overlap = int(overlap.sum())
    frame = frame[~overlap].reset_index(drop=True)

    outcome_dates: dict[int, list[str]] = {}
    for subject_id, start in outcome_cohort.episodes:
        outcome_dates.setdefault(subject_id, []).append(start)

    index_dt = pd.to_datetime(frame["index_date"])
    low = index_dt + pd.Timedelta(TIME_AT_RISK_START, "D")
    high = index_dt + pd.Timedelta(TIME_AT_RISK_END, "D")

    outcome_flag = np.zeros(len(frame), dtype=int)
    days_to_event = np.full(len(frame), np.nan)
    for i, person_id in enumerate(frame["person_id"]):
        for date_str in outcome_dates.get(person_id, ()):
            event = pd.Timestamp(date_str)
            if low.iloc[i] <= event <= high.iloc[i]:
                outcome_flag[i] = 1
                days_to_event[i] = (event - index_dt.iloc[i]).days
                break
    frame["outcome"] = outcome_flag
    frame["days_to_event"] = days_to_event
    frame.attrs["n_dropped_overlap"] = n_overlap
    return frame


def fit_propensity(frame: pd.DataFrame, seed: int = 0) -> np.ndarray:
    """Propensity score from the baseline covariates.

    Scaled before fitting because eGFR and HbA1c are on wildly different scales
    from the binary flags, and an unscaled L2 penalty would shrink their
    coefficients toward zero purely because of their units.
    """
    X = StandardScaler().fit_transform(frame[COVARIATE_NAMES].to_numpy(dtype=float))
    y = frame["treatment"].to_numpy()
    model = LogisticRegression(max_iter=2000, random_state=seed)
    model.fit(X, y)
    return np.clip(model.predict_proba(X)[:, 1], 1e-4, 1 - 1e-4)


def _binomial_rd(y1: np.ndarray, y0: np.ndarray) -> tuple[float, float, float, float, float]:
    """Risk difference with a Wald interval."""
    p1, p0 = float(np.mean(y1)), float(np.mean(y0))
    n1, n0 = len(y1), len(y0)
    se = float(np.sqrt(p1 * (1 - p1) / max(n1, 1) + p0 * (1 - p0) / max(n0, 1)))
    rd = p1 - p0
    return p1, p0, rd, se, rd


def crude(frame: pd.DataFrame) -> Estimate:
    treated = frame.loc[frame["treatment"] == 1, "outcome"].to_numpy()
    control = frame.loc[frame["treatment"] == 0, "outcome"].to_numpy()
    p1, p0, rd, se, _ = _binomial_rd(treated, control)
    return Estimate(
        "Crude (no adjustment)", p1, p0, rd, se, rd - 1.96 * se, rd + 1.96 * se,
        float(len(treated)), float(len(control)),
        note="channelling by indication is unadjusted here",
    )


def iptw(frame: pd.DataFrame, ps: np.ndarray) -> Estimate:
    """Stabilised IPTW. Stabilisation keeps the pseudo-population the size of
    the real one, which keeps the Wald interval interpretable."""
    t = frame["treatment"].to_numpy()
    y = frame["outcome"].to_numpy(dtype=float)
    p_treat = t.mean()
    weights = np.where(t == 1, p_treat / ps, (1 - p_treat) / (1 - ps))

    w1, w0 = weights[t == 1], weights[t == 0]
    y1, y0 = y[t == 1], y[t == 0]
    p1 = float(np.average(y1, weights=w1))
    p0 = float(np.average(y0, weights=w0))

    # Effective sample size, not row count: with weights the variance behaves
    # as if the study were smaller, and using n would understate it.
    ess1 = float(w1.sum() ** 2 / np.sum(w1**2))
    ess0 = float(w0.sum() ** 2 / np.sum(w0**2))
    se = float(np.sqrt(p1 * (1 - p1) / ess1 + p0 * (1 - p0) / ess0))
    rd = p1 - p0
    return Estimate(
        "IPTW (stabilised)", p1, p0, rd, se, rd - 1.96 * se, rd + 1.96 * se, ess1, ess0,
        note=f"effective n {ess1 + ess0:.0f} of {len(frame)}",
    )


def ps_match(frame: pd.DataFrame, ps: np.ndarray, caliper: float = 0.2) -> Estimate:
    """1:1 nearest-neighbour matching without replacement on the PS logit.

    Caliper is in SDs of the logit PS, the usual 0.2 convention. Unmatched
    treated subjects are reported, because the matched estimand is defined by
    whoever survived matching and a count that is not reported is a silent
    change of population.
    """
    t = frame["treatment"].to_numpy()
    y = frame["outcome"].to_numpy(dtype=float)
    logit = np.log(ps / (1 - ps))
    threshold = caliper * logit.std()

    treated_idx = np.flatnonzero(t == 1)
    control_idx = list(np.flatnonzero(t == 0))
    control_logits = {i: logit[i] for i in control_idx}

    pairs = []
    # Greedy nearest neighbour in random order. Ordering by PS would
    # systematically advantage whichever tail is processed first.
    order = np.random.default_rng(0).permutation(treated_idx)
    available = dict(control_logits)
    for i in order:
        if not available:
            break
        keys = np.fromiter(available.keys(), dtype=int)
        values = np.fromiter(available.values(), dtype=float)
        distances = np.abs(values - logit[i])
        best = int(np.argmin(distances))
        if distances[best] <= threshold:
            pairs.append((int(i), int(keys[best])))
            del available[int(keys[best])]

    if not pairs:
        raise ValueError("no treated subject matched within the caliper")

    y1 = y[[a for a, _ in pairs]]
    y0 = y[[b for _, b in pairs]]
    p1, p0, rd, se, _ = _binomial_rd(y1, y0)
    n_unmatched = len(treated_idx) - len(pairs)
    return Estimate(
        "PS matching (1:1, caliper 0.2 SD)", p1, p0, rd, se, rd - 1.96 * se, rd + 1.96 * se,
        float(len(pairs)), float(len(pairs)),
        note=f"{n_unmatched} of {len(treated_idx)} treated unmatched",
    )


def ps_stratify(frame: pd.DataFrame, ps: np.ndarray, n_strata: int = 5) -> Estimate:
    """Mantel-Haenszel-style stratification on PS quintiles."""
    t = frame["treatment"].to_numpy()
    y = frame["outcome"].to_numpy(dtype=float)
    edges = np.quantile(ps, np.linspace(0, 1, n_strata + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    stratum = np.digitize(ps, edges[1:-1])

    total_weight = 0.0
    weighted_rd = 0.0
    var = 0.0
    risks1, risks0 = [], []
    for s in range(n_strata):
        mask = stratum == s
        y1, y0 = y[mask & (t == 1)], y[mask & (t == 0)]
        if len(y1) == 0 or len(y0) == 0:
            continue
        weight = mask.sum()
        p1, p0 = y1.mean(), y0.mean()
        weighted_rd += weight * (p1 - p0)
        var += weight**2 * (p1 * (1 - p1) / len(y1) + p0 * (1 - p0) / len(y0))
        total_weight += weight
        risks1.append((weight, p1))
        risks0.append((weight, p0))

    rd = weighted_rd / total_weight
    se = float(np.sqrt(var) / total_weight)
    p1 = sum(w * p for w, p in risks1) / total_weight
    p0 = sum(w * p for w, p in risks0) / total_weight
    return Estimate(
        f"PS stratification ({n_strata} strata)", p1, p0, rd, se,
        rd - 1.96 * se, rd + 1.96 * se, float((t == 1).sum()), float((t == 0).sum()),
    )


def preference_score_equipoise(ps: np.ndarray, treatment: np.ndarray) -> dict[str, float]:
    """Fraction of subjects in clinical equipoise, on the preference scale.

    The preference score rescales the PS by the overall treated proportion, so
    that 0.5 means 'equally likely to get either drug given this database's
    prescribing', not 'equally likely in the abstract'. OHDSI's convention is
    that a study is interpretable when a substantial share sits in [0.3, 0.7];
    a comparison outside that range is extrapolating.
    """
    p_treat = float(treatment.mean())
    odds = ps / (1 - ps)
    preference = odds * (1 - p_treat) / p_treat
    preference = preference / (1 + preference)
    return {
        "proportion_in_equipoise": float(np.mean((preference >= 0.3) & (preference <= 0.7))),
        "proportion_extreme": float(np.mean((preference < 0.1) | (preference > 0.9))),
        "mean_preference_treated": float(preference[treatment == 1].mean()),
        "mean_preference_comparator": float(preference[treatment == 0].mean()),
    }


def run(frame: pd.DataFrame, seed: int = 0) -> StudyResult:
    """Fit the PS and produce all four estimates with balance diagnostics."""
    ps = fit_propensity(frame, seed=seed)
    t = frame["treatment"].to_numpy()

    p_treat = t.mean()
    weights = np.where(t == 1, p_treat / ps, (1 - p_treat) / (1 - ps))

    estimates = [crude(frame), ps_match(frame, ps), iptw(frame, ps), ps_stratify(frame, ps)]
    return StudyResult(
        estimates=estimates,
        propensity=ps,
        treatment=t,
        balance_before=standardised_differences(frame, t),
        balance_after=standardised_differences(frame, t, weights=weights),
        equipoise=preference_score_equipoise(ps, t),
        analysis_frame=frame,
    )

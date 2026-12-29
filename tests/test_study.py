"""Invariants for the OMOP study package.

Two of these pin bugs that were found while building this, and both were silent
failures that produced plausible numbers rather than errors. Those are marked.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from omopstudy import cdm, circe, covariates, diagnostics, estimation  # noqa: E402
from omopstudy.loaders import OmopConnection, OmopConnectionError  # noqa: E402
from omopstudy.simulate import GeneratorConfig, build_database  # noqa: E402

COHORT_FILES = {
    "sglt2": ROOT / "cohorts" / "sglt2_new_users.json",
    "sulfonylurea": ROOT / "cohorts" / "sulfonylurea_new_users.json",
    "outcome": ROOT / "cohorts" / "hf_hospitalisation.json",
}


@pytest.fixture(scope="module")
def study():
    """One CDM and one full analysis, reused across tests."""
    conn, truth = build_database(config=GeneratorConfig(n_persons=8000, seed=4321))
    cohorts = {
        "sglt2": circe.instantiate_and_write(conn, COHORT_FILES["sglt2"], 1, "SGLT2"),
        "sulfonylurea": circe.instantiate_and_write(conn, COHORT_FILES["sulfonylurea"], 2, "SU"),
        "outcome": circe.instantiate_and_write(conn, COHORT_FILES["outcome"], 3, "HF"),
    }
    frame = estimation.assemble(
        conn,
        cohorts["sglt2"],
        cohorts["sulfonylurea"],
        cohorts["outcome"],
        covariates.build(conn, cohorts["sglt2"].index_dates()),
        covariates.build(conn, cohorts["sulfonylurea"].index_dates()),
    )
    result = estimation.run(frame)
    return {"conn": conn, "truth": truth, "cohorts": cohorts, "frame": frame, "result": result}


# --- CDM conformance ---------------------------------------------------------


def test_cdm_tables_use_the_specification_column_names():
    """A near-miss schema gives up the only benefit of using the CDM."""
    conn = cdm.connect()
    cdm.create_schema(conn)
    expected = {
        "person": {"person_id", "gender_concept_id", "year_of_birth", "race_concept_id"},
        "condition_occurrence": {
            "condition_occurrence_id",
            "person_id",
            "condition_concept_id",
            "condition_start_date",
            "condition_type_concept_id",
        },
        "drug_exposure": {
            "drug_exposure_id",
            "person_id",
            "drug_concept_id",
            "drug_exposure_start_date",
            "drug_exposure_end_date",
        },
        "observation_period": {
            "person_id",
            "observation_period_start_date",
            "observation_period_end_date",
        },
        "cohort": {"cohort_definition_id", "subject_id", "cohort_start_date", "cohort_end_date"},
    }
    for table, required in expected.items():
        columns = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        assert required <= columns, f"{table} is missing {required - columns}"


def test_cohort_table_allows_repeat_episodes_per_subject():
    """The OHDSI cohort table has no primary key on subject_id alone.

    If it did, a recurrent outcome cohort could not be stored, and the
    insert would fail rather than the analysis being wrong — which is why
    this is worth asserting rather than assuming.
    """
    conn = cdm.connect()
    cdm.create_schema(conn)
    conn.executemany(
        "INSERT INTO cohort VALUES (?, ?, ?, ?)",
        [(3, 1, "2015-01-01", "2015-01-02"), (3, 1, "2016-05-05", "2016-05-06")],
    )
    conn.commit()
    assert conn.execute("SELECT COUNT(*) FROM cohort WHERE subject_id = 1").fetchone()[0] == 2


# --- the generator's truth ---------------------------------------------------


def test_truth_is_a_counterfactual_contrast_not_an_observed_one(study):
    """The true RD must differ from the crude RD, or there is no confounding
    and the whole study design is untested."""
    truth = study["truth"]
    assert truth.true_risk_difference < 0, "SGLT2 was specified as protective"
    assert truth.crude_risk_difference > 0, "confounding should invert the crude sign"
    assert abs(truth.confounding_bias) > 0.02


def test_generator_truth_matches_the_configured_effect_for_small_effects():
    """A modest effect is realised almost exactly."""
    _, truth = build_database(
        config=GeneratorConfig(n_persons=6000, seed=99, true_risk_difference=-0.02)
    )
    assert truth.true_risk_difference == pytest.approx(-0.02, abs=0.004)


def test_large_configured_effects_are_attenuated_by_probability_clipping():
    """A constant risk difference is not achievable near the floor.

    Baseline one-year HF risk is ~4.5%, so a configured RD of -0.04 would send
    a large share of the population below zero risk. The generator clips to
    [0.001, 0.95], which attenuates the *realised* RD toward zero: -0.04
    configured comes out at about -0.033.

    This is why ``GroundTruth.true_risk_difference`` is computed from the
    realised potential outcomes rather than copied from the config. Scoring the
    analysis against the configured value instead would charge the estimator
    with ~0.007 of bias that belongs to the generator.
    """
    _, truth = build_database(
        config=GeneratorConfig(n_persons=6000, seed=99, true_risk_difference=-0.04)
    )
    assert -0.04 < truth.true_risk_difference < -0.025
    assert abs(truth.true_risk_difference) < 0.04, "clipping must attenuate, never amplify"


# --- Circe interpreter -------------------------------------------------------


def test_unsupported_circe_features_raise_rather_than_being_ignored():
    """Silently dropping a criterion yields the wrong cohort with no error,
    which is the worst available failure mode here."""
    conn, _ = build_database(config=GeneratorConfig(n_persons=300, seed=1))
    definition = circe.load_definition(COHORT_FILES["sglt2"])

    censoring = json.loads(json.dumps(definition))
    censoring["CensoringCriteria"] = [{"ConditionOccurrence": {"CodesetId": 1}}]
    with pytest.raises(circe.UnsupportedCirceFeature):
        circe.instantiate(conn, censoring, 1, "x")

    any_group = json.loads(json.dumps(definition))
    any_group["InclusionRules"][0]["expression"]["Type"] = "ANY"
    with pytest.raises(circe.UnsupportedCirceFeature):
        circe.instantiate(conn, any_group, 1, "x")

    mapped = json.loads(json.dumps(definition))
    mapped["ConceptSets"][0]["expression"]["items"][0]["includeMapped"] = True
    with pytest.raises(circe.UnsupportedCirceFeature):
        circe.instantiate(conn, mapped, 1, "x")


def test_include_descendants_resolves_through_concept_ancestor():
    """A descendant written to concept_ancestor must be picked up, and the
    concept must remain its own ancestor at level 0."""
    conn, _ = build_database(config=GeneratorConfig(n_persons=200, seed=2))
    conn.execute(
        "INSERT INTO concept (concept_id, concept_name, domain_id, vocabulary_id, "
        "concept_class_id, standard_concept, concept_code, valid_start_date, valid_end_date) "
        "VALUES (99001, 'empagliflozin', 'Drug', 'RxNorm', 'Ingredient', 'S', '1545653', "
        "'1970-01-01', '2099-12-31')"
    )
    conn.execute("INSERT INTO concept_ancestor VALUES (?, 99001, 1, 1)", (cdm.SGLT2,))
    conn.commit()

    definition = circe.load_definition(COHORT_FILES["sglt2"])
    codesets = circe.resolve_all_concept_sets(conn, definition)
    assert codesets[0] == {cdm.SGLT2, 99001}


def test_inclusion_rules_only_ever_remove_subjects(study):
    """Regression: renaming a variable let an inclusion rule's own event query
    overwrite the cohort's event list, so a rule *grew* the cohort from 886 to
    3000. The count moved in a direction that is arithmetically impossible, and
    nothing raised."""
    for name, result in study["cohorts"].items():
        running = result.initial_count
        for rule in result.attrition:
            assert rule.remaining <= running, f"{name}: rule {rule.name!r} increased the cohort"
            assert rule.dropped >= 0
            running = rule.remaining


def test_inclusion_rules_actually_remove_somebody(study):
    """A rule that never fires proves only that the JSON parsed."""
    attrition = diagnostics.attrition_table(study["cohorts"])
    assert attrition["dropped"].sum() > 0
    exposure = attrition[attrition["cohort"] == "sglt2"]
    assert not exposure.empty
    assert (exposure["dropped"] > 0).sum() >= 2, "T2DM and metformin rules should both bite"


def test_all_limit_keeps_repeat_outcomes_that_first_would_lose():
    """Regression: the outcome cohort used PrimaryCriteriaLimit "First", so for
    anyone with baseline heart failure the index event was their *comorbidity*
    record, not the hospitalisation. The inpatient rule then dropped them and
    their real outcome vanished. 666 subjects became 981 when fixed — a third of
    all outcomes were silently missing."""
    conn, _ = build_database(config=GeneratorConfig(n_persons=6000, seed=77))

    definition = circe.load_definition(COHORT_FILES["outcome"])
    assert definition["PrimaryCriteria"]["PrimaryCriteriaLimit"]["Type"] == "All"
    with_all = circe.instantiate(conn, definition, 3, "HF")

    first_only = json.loads(json.dumps(definition))
    first_only["PrimaryCriteria"]["PrimaryCriteriaLimit"]["Type"] = "First"
    with_first = circe.instantiate(conn, first_only, 3, "HF")

    assert with_all.n_subjects > with_first.n_subjects


def test_observation_window_excludes_subjects_without_lookback():
    """Without the prior-observation requirement, 'no prior exposure' means
    'no data', and the new-user design quietly stops being one."""
    conn, _ = build_database(config=GeneratorConfig(n_persons=1500, seed=5))
    definition = circe.load_definition(COHORT_FILES["sglt2"])
    codesets = circe.resolve_all_concept_sets(conn, definition)

    with_window = circe.primary_events(conn, definition, codesets)

    no_window = json.loads(json.dumps(definition))
    no_window["PrimaryCriteria"]["ObservationWindow"] = {"PriorDays": 0, "PostDays": 0}
    without_window = circe.primary_events(conn, no_window, codesets)

    assert len(with_window) <= len(without_window)


# --- covariates --------------------------------------------------------------


def test_covariates_are_measured_strictly_before_index(study):
    """A covariate recorded on or after index can be a consequence of
    treatment; adjusting for it blocks part of the causal path."""
    conn = study["conn"]
    cohort = study["cohorts"]["sglt2"]
    index_dates = cohort.index_dates()

    subject = next(iter(index_dates))
    index_date = index_dates[subject]
    before = covariates.build(conn, {subject: index_date})["prior_heart_failure"].iloc[0]

    # Write a heart-failure record exactly on the index date. It must not count.
    conn.execute(
        "INSERT INTO condition_occurrence (person_id, condition_concept_id, "
        "condition_start_date, condition_type_concept_id) VALUES (?, ?, ?, ?)",
        (subject, cdm.HEART_FAILURE, index_date, cdm.TYPE_EHR),
    )
    conn.commit()
    after = covariates.build(conn, {subject: index_date})["prior_heart_failure"].iloc[0]
    assert after == before, "a same-day diagnosis leaked into the baseline covariates"

    conn.execute(
        "DELETE FROM condition_occurrence WHERE person_id = ? AND condition_start_date = ? "
        "AND condition_concept_id = ?",
        (subject, index_date, cdm.HEART_FAILURE),
    )
    conn.commit()


def test_standardised_differences_use_the_unweighted_denominator(study):
    """Austin's convention. Using the weighted SD after adjustment lets a
    variance-inflating method look like it improved balance."""
    frame = study["frame"]
    treatment = frame["treatment"].to_numpy()
    uniform = np.ones(len(frame))
    unweighted = covariates.standardised_differences(frame, treatment)
    with_uniform_weights = covariates.standardised_differences(frame, treatment, weights=uniform)
    np.testing.assert_allclose(
        unweighted["smd"].to_numpy(), with_uniform_weights["smd"].to_numpy(), atol=1e-12
    )


# --- estimation --------------------------------------------------------------


def test_cohorts_are_mutually_exclusive(study):
    assert study["frame"].attrs["n_dropped_overlap"] == 0
    assert not study["frame"]["person_id"].duplicated().any()


def test_outcomes_fall_inside_the_time_at_risk_window(study):
    frame = study["frame"]
    events = frame.loc[frame["outcome"] == 1, "days_to_event"]
    assert events.notna().all()
    assert events.min() >= estimation.TIME_AT_RISK_START
    assert events.max() <= estimation.TIME_AT_RISK_END


def test_crude_estimate_is_confounded_and_adjustment_fixes_it(study):
    """The headline claim, as a test rather than a sentence in the README."""
    truth = study["truth"].true_risk_difference
    estimates = {e.method: e for e in study["result"].estimates}

    crude = estimates["Crude (no adjustment)"]
    assert not (crude.ci_low <= truth <= crude.ci_high), "crude should miss the truth"
    assert crude.risk_difference > 0 > truth, "crude should have the wrong sign"

    for method, estimate in estimates.items():
        if method.startswith("Crude"):
            continue
        assert estimate.ci_low <= truth <= estimate.ci_high, f"{method} missed the truth"
        assert abs(estimate.risk_difference - truth) < 0.015, f"{method} is too far off"


def test_adjustment_improves_covariate_balance(study):
    before = study["result"].balance_before["smd"].abs().max()
    after = study["result"].balance_after["smd"].abs().max()
    assert before > 0.1, "no imbalance to fix means adjustment is untested"
    assert after < 0.1
    assert after < before


def test_preference_score_equipoise_is_reported(study):
    equipoise = study["result"].equipoise
    assert 0.0 <= equipoise["proportion_in_equipoise"] <= 1.0
    assert equipoise["proportion_in_equipoise"] > 0.5


def test_diagnostics_checks_all_pass(study):
    checks = diagnostics.diagnostics_summary(
        study["cohorts"], study["frame"], study["result"], study["result"].equipoise
    )
    failed = checks[~checks["pass"]]
    assert failed.empty, f"failing diagnostics: {failed['check'].tolist()}"


def test_iptw_reports_effective_sample_size_not_row_count(study):
    """With weights the variance behaves as if the study were smaller."""
    iptw = next(e for e in study["result"].estimates if e.method.startswith("IPTW"))
    assert iptw.n_treated + iptw.n_comparator < len(study["frame"])


# --- loaders -----------------------------------------------------------------


def test_real_instance_loader_refuses_to_fall_back_to_synthetic_data():
    """A loader that degrades to synthetic data on failure is how a simulated
    number ends up in a slide labelled as real."""
    connection = OmopConnection(url="postgresql+psycopg://nobody@127.0.0.1:1/none", cdm_schema="cdm")
    with pytest.raises(OmopConnectionError):
        connection.connect()


def test_connection_errors_do_not_leak_the_password():
    connection = OmopConnection(
        url="postgresql+psycopg://user:hunter2@host:5432/db", cdm_schema="cdm"
    )
    assert "hunter2" not in connection._safe_url()


def test_eunomia_raises_a_useful_message_rather_than_pretending():
    from omopstudy.loaders import load_eunomia

    with pytest.raises(NotImplementedError, match="R package"):
        load_eunomia()

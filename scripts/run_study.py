"""Run the whole study end to end and write every table to results/.

    python scripts/run_study.py
    python scripts/run_study.py --persons 50000 --seed 7
    python scripts/run_study.py --db study.sqlite    # keep the CDM for inspection
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from omopstudy import cdm, circe, covariates, diagnostics, estimation  # noqa: E402
from omopstudy.simulate import GeneratorConfig, build_database  # noqa: E402

COHORTS = [
    ("sglt2_new_users", 1, "SGLT2 inhibitor new users"),
    ("sulfonylurea_new_users", 2, "Sulfonylurea new users"),
    ("hf_hospitalisation", 3, "Heart failure hospitalisation"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persons", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20241229)
    parser.add_argument("--db", type=str, default=None, help="persist the CDM here")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    args.results.mkdir(parents=True, exist_ok=True)

    config = GeneratorConfig(n_persons=args.persons, seed=args.seed)
    conn, truth = build_database(args.db, config)
    print(f"CDM built: {args.persons:,} persons")
    for table, count in cdm.table_counts(conn).items():
        if count:
            print(f"  {table:<22} {count:>9,}")

    # --- cohorts ----------------------------------------------------------
    results: dict[str, circe.CohortResult] = {}
    for filename, cohort_id, name in COHORTS:
        results[name] = circe.instantiate_and_write(
            conn, ROOT / "cohorts" / f"{filename}.json", cohort_id, name
        )

    counts = diagnostics.cohort_counts(results)
    attrition = diagnostics.attrition_table(results)
    index_dist = diagnostics.index_date_distribution(results)
    print("\nCohort counts")
    print(counts.to_string(index=False))
    print("\nInclusion-rule attrition")
    print(attrition.to_string(index=False))

    # --- analysis ---------------------------------------------------------
    treated = results["SGLT2 inhibitor new users"]
    comparator = results["Sulfonylurea new users"]
    outcome = results["Heart failure hospitalisation"]

    frame = estimation.assemble(
        conn,
        treated,
        comparator,
        outcome,
        covariates.build(conn, treated.index_dates()),
        covariates.build(conn, comparator.index_dates()),
    )
    study = estimation.run(frame)

    prevalence = diagnostics.covariate_prevalence(frame, study.balance_before, study.balance_after)
    tar = diagnostics.time_at_risk(conn, frame, estimation.TIME_AT_RISK_END)
    overlap = diagnostics.propensity_overlap(study.propensity, study.treatment)
    checks = diagnostics.diagnostics_summary(results, frame, study, study.equipoise)

    estimates = study.table()
    estimates["true_risk_difference"] = truth.true_risk_difference
    estimates["bias"] = estimates["risk_difference"] - truth.true_risk_difference
    estimates["covers_truth"] = (estimates["ci_low"] <= truth.true_risk_difference) & (
        truth.true_risk_difference <= estimates["ci_high"]
    )

    print("\nCovariate balance (top 5 by pre-adjustment imbalance)")
    print(prevalence.head(5).to_string(index=False))
    print("\nTime at risk")
    print(tar.to_string(index=False))
    print("\nDiagnostics")
    print(checks.to_string(index=False))

    print(f"\nTRUE risk difference (from the generator): {truth.true_risk_difference:+.4f}")
    print(
        estimates[
            ["method", "risk_difference", "ci_low", "ci_high", "bias", "covers_truth", "note"]
        ].to_string(index=False)
    )

    truth_payload = {
        "true_risk_difference": truth.true_risk_difference,
        "true_risk_sglt2": truth.true_risk_sglt2,
        "true_risk_sulfonylurea": truth.true_risk_sulfonylurea,
        "n_eligible_in_generator": truth.n_eligible,
        "generator_crude_risk_difference": truth.crude_risk_difference,
        "generator_confounding_bias": truth.confounding_bias,
        "n_persons": args.persons,
        "seed": args.seed,
        "equipoise": study.equipoise,
        "max_abs_smd_before": float(study.balance_before["smd"].abs().max()),
        "max_abs_smd_after": float(study.balance_after["smd"].abs().max()),
        "analysis_n": int(len(frame)),
        "analysis_outcomes": int(frame["outcome"].sum()),
    }

    for name, table in [
        ("cohort_counts", counts),
        ("attrition", attrition),
        ("index_date_distribution", index_dist),
        ("covariate_prevalence", prevalence),
        ("time_at_risk", tar),
        ("propensity_overlap", overlap),
        ("diagnostics_checks", checks),
        ("effect_estimates", estimates.drop(columns=["note"]).join(estimates["note"])),
    ]:
        table.to_csv(args.results / f"{name}.csv", index=False)
    (args.results / "ground_truth.json").write_text(json.dumps(truth_payload, indent=2))

    print(f"\nWrote {len(list(args.results.glob('*')))} files to {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

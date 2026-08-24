"""Validate a regenerated or released output directory against headline results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_TABLES = {
    "Table1_prediction_sample_by_year.csv",
    "Table2_locked_test_regression_performance.csv",
    "Table3_locked_test_event_prediction.csv",
    "Table4_bootstrap_intervals.csv",
    "Table5_live_vs_frozen_frame_decomposition.csv",
    "Table_S1_annual_data_completeness.csv",
    "Table_S2_category_metric_sizes.csv",
    "Table_S3_reconstructed_vs_supplied_percentile.csv",
    "Table_S4_calibration_deciles.csv",
    "Table_S5_rolling_origin_performance.csv",
    "Table_S6_cluster_bootstrap_replicates.csv",
    "Table_S7_locked_test_predictions.csv",
}

EXPECTED_FIGURES = {
    "Fig1_forecast_timeline.png",
    "Fig2_rolling_rmse.png",
    "Fig3_large_move_discrimination.png",
    "Fig4_probability_calibration.png",
    "Fig5_live_frozen_divergence.png",
}


def assert_close(actual: float, expected: float, tolerance: float, label: str) -> None:
    if not np.isfinite(actual) or abs(actual - expected) > tolerance:
        raise AssertionError(f"{label}: expected {expected} ± {tolerance}, got {actual}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, default=Path("reference_outputs"))
    args = parser.parse_args()
    root = args.candidate.resolve()
    tables = root / "tables"
    figures = root / "figures"

    missing_tables = EXPECTED_TABLES - {path.name for path in tables.glob("*.csv")}
    missing_figures = EXPECTED_FIGURES - {path.name for path in figures.glob("*.png")}
    if missing_tables or missing_figures:
        raise AssertionError(
            f"Missing tables={sorted(missing_tables)}; missing figures={sorted(missing_figures)}"
        )

    summary = json.loads((root / "analysis_summary.json").read_text(encoding="utf-8"))
    validation = json.loads((root / "validation_report.json").read_text(encoding="utf-8"))
    if validation["overall_assessment"] != "Ready to share":
        raise AssertionError("Validation report is not Ready to share")
    if summary["random_seed"] != 20260824:
        raise AssertionError("Unexpected random seed")
    if summary["sample"]["complete_prediction_pairs_n"] != 103670:
        raise AssertionError("Unexpected prediction-pair count")

    regression = pd.read_csv(tables / "Table2_locked_test_regression_performance.csv")
    events = pd.read_csv(tables / "Table3_locked_test_event_prediction.csv")
    predictions = pd.read_csv(tables / "Table_S7_locked_test_predictions.csv")

    persistence_rmse = regression.loc[regression["model"].eq("Persistence"), "rmse"].iloc[0]
    horizon_rmse = regression.loc[regression["model"].eq("Horizon-augmented"), "rmse"].iloc[0]
    improvement = 100 * (persistence_rmse - horizon_rmse) / persistence_rmse
    upward_auc = events.query(
        "target == 'Upward move >=10 pp' and model == 'Horizon-augmented'"
    )["roc_auc"].iloc[0]
    downward_auc = events.query(
        "target == 'Downward move <=-10 pp' and model == 'Horizon-augmented'"
    )["roc_auc"].iloc[0]

    assert_close(improvement, 10.7, 0.5, "RMSE improvement (%)")
    assert_close(upward_auc, 0.753, 0.005, "Upward ROC AUC")
    assert_close(downward_auc, 0.792, 0.005, "Downward ROC AUC")
    if len(predictions) != summary["locked_test"]["test_pairs_n"]:
        raise AssertionError("Prediction file row count does not match summary")
    forbidden = {"journal_key", "title", "issn", "eissn"} & set(predictions.columns)
    if forbidden or "journal_id" not in predictions.columns:
        raise AssertionError(f"Prediction identifiers are unsafe or missing: {sorted(forbidden)}")
    if not predictions["journal_id"].astype(str).str.fullmatch(r"[0-9a-f]{16}").all():
        raise AssertionError("journal_id is not a 16-character hexadecimal pseudonym")

    print(
        json.dumps(
            {
                "status": "PASS",
                "candidate": str(root),
                "prediction_pairs": int(summary["sample"]["complete_prediction_pairs_n"]),
                "locked_test_rows": int(len(predictions)),
                "rmse_improvement_pct": float(improvement),
                "upward_auc": float(upward_auc),
                "downward_auc": float(downward_auc),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

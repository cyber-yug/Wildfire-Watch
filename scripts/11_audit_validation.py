from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfirewatch.evaluation.audit import (
    KEYS, TARGET, daily_prioritization, historical_predictions, metric_audit,
    next_day_targets, prepare_predictions, probability_errors, reliability_table,
    threshold_audit,
)
from wildfirewatch.evaluation.calibration import brier_check, undo_balanced_weighting
from wildfirewatch.evaluation.calibration import reliability_table as quantile_reliability
from wildfirewatch.utils.identifiers import pad_ats_trm


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit validation predictions and daily prioritization.")
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = args.output_dir or root / "outputs" / "validation_audit"
    cfg = yaml.safe_load((root / "config/model.yaml").read_text())
    project = yaml.safe_load((root / "config/project.yaml").read_text())
    data_cfg = yaml.safe_load((root / "config/data.yaml").read_text())
    inputs = {
        "predictions": root / "outputs/predictions/validation_predictions.csv",
        "metrics": root / "outputs/metrics/threshold_independent_metrics.csv",
        "thresholds": root / "outputs/metrics/threshold_dependent_metrics.csv",
        "dataset": root / cfg["dataset"],
        "fires": root / "data/interim/wildfires_with_township_assignment.csv",
        "townships": root / data_cfg["study_area"]["township_list"],
    }
    # Python's float parser preserves CSV round trips without pandas' deprecated option.
    predictions = prepare_predictions(pd.read_csv(
        inputs["predictions"], dtype={"TRM": "string"}, converters={"probability": float},
    ))
    expected_models = {"baseline", "decision_tree", "logistic_regression", "random_forest"}
    if set(predictions["model"]) != expected_models:
        raise ValueError("Expected baseline, decision tree, logistic regression and random forest")
    validation = predictions.loc[predictions["split"].eq("validation")].copy()
    reference = predictions.loc[predictions["model"].eq("baseline")].copy()
    train = reference.loc[reference["split"].eq("train")]
    val = reference.loc[reference["split"].eq("validation")]
    approved = pad_ats_trm(pd.read_csv(inputs["townships"], dtype={"TRM": "string"})["TRM"])
    if approved.isna().any() or approved.duplicated().any():
        raise ValueError("Missing or repeated IDs in approved study area")
    if len(approved) != data_cfg["study_area"]["n_townships"]:
        raise ValueError("Approved study area count differs from configuration")

    boundaries = {
        "train": (project["years"]["start"], cfg["split"]["train_end_year"]),
        "validation": (cfg["split"]["train_end_year"] + 1, cfg["split"]["validation_end_year"]),
    }
    for split, (start, end) in boundaries.items():
        dates = pd.date_range(f"{start}-01-01", f"{end}-12-31")
        season = project["fire_season"]
        dates = dates[(dates.month >= season["start_month"]) & (dates.month <= season["end_month"])]
        expected = pd.MultiIndex.from_product([approved, dates], names=KEYS)
        actual = pd.MultiIndex.from_frame(reference.loc[reference["split"].eq(split), KEYS])
        if len(actual.symmetric_difference(expected)):
            raise ValueError(f"{split} does not cover the approved township/calendar grid")

    checks = []

    def check(name: str, mismatches: int, detail: str = "") -> None:
        checks.append({"check": name, "mismatches": int(mismatches), "passed": mismatches == 0, "detail": detail})

    last_day = pd.Timestamp(f"{cfg['split']['validation_end_year']}-12-31")
    panel = pd.read_parquet(inputs["dataset"], filters=[("date", "<=", last_day)])
    panel["TRM"] = pad_ats_trm(panel["TRM"])
    panel["date"] = pd.to_datetime(panel["date"])
    aligned = reference.merge(
        panel[[*KEYS, TARGET, "split"]], on=KEYS, how="left",
        suffixes=("_saved", "_source"), validate="one_to_one", indicator=True,
    )
    check("saved targets and splits match dataset", (
        aligned["_merge"].ne("both") | aligned[f"{TARGET}_saved"].ne(aligned[f"{TARGET}_source"])
        | aligned["split_saved"].ne(aligned["split_source"])
    ).sum())
    fires = pd.read_csv(inputs["fires"], usecols=["TRM", "reported_datetime"], dtype={"TRM": "string"})
    rebuilt = next_day_targets(val, fires)
    check("validation targets match next-day reports", rebuilt[TARGET].ne(rebuilt["rebuilt_target"]).sum())

    recorded = pd.read_csv(inputs["metrics"])
    thresholds = pd.read_csv(inputs["thresholds"], converters={"threshold": float})
    metrics = metric_audit(validation, recorded)
    for column in ["ap_difference", "brier_difference", "brier_library_difference"]:
        check(column, (~np.isfinite(metrics[column]) | metrics[column].abs().gt(1e-12)).sum())
    threshold_results = threshold_audit(validation, thresholds)
    for column in ["code_f1", "saved_prediction_f1", "recorded_f1", "recorded_selection_f1"]:
        check(column + " matches independent maximum", (~np.isclose(
            threshold_results[column], threshold_results["independent_max_f1"], atol=1e-12, rtol=0,
        )).sum())
    for column in ["label_mismatches", "recorded_threshold_mismatches"]:
        check(column, threshold_results[column].sum())

    model_details, score_rows = {}, []
    for name in sorted(expected_models):
        path = root / "models/trained" / f"{name}.joblib"
        inputs[name] = path
        bundle = joblib.load(path)
        model, features = bundle["model"], list(bundle["features"])
        if bundle.get("target") != TARGET:
            raise ValueError(f"Unexpected target in {name}")
        saved = validation.loc[validation["model"].eq(name)]
        joined = saved.merge(panel[[*KEYS, *features]], on=KEYS, how="left", validate="one_to_one", indicator=True)
        if not joined["_merge"].eq("both").all():
            raise ValueError(f"Missing model inputs for {name}")
        positive_col = list(model.classes_).index(1)
        scores = model.predict_proba(joined[features])[:, positive_col]
        difference = np.abs(scores - joined["probability"].to_numpy())
        bad = ~np.isfinite(difference) | (difference > 1e-12)
        check(name + " saved scores match model", bad.sum())
        score_rows.append({"model": name, "n_rows": len(joined), "max_absolute_difference": difference.max(), "mismatches": int(bad.sum())})
        params = model.get_params(deep=True) if hasattr(model, "get_params") else {}
        model_details[name] = {
            "features": features, "classes": list(model.classes_),
            "class_weight": {k: v for k, v in params.items() if k.endswith("class_weight")},
        }

    # Gautam's Brier question: undo class_weight='balanced' with the training rate only,
    # then compare with always predicting that rate.
    train_rate = float(train[TARGET].mean())
    weighted = {name for name, d in model_details.items() if "balanced" in d["class_weight"].values()}
    brier = brier_check(validation, train_rate, weighted)
    corrected_reliability = []
    for name, group in validation.groupby("model"):
        p = undo_balanced_weighting(group["probability"], train_rate) if name in weighted else group["probability"]
        corrected_reliability.append(quantile_reliability(group[TARGET], p).assign(model=name))

    history = historical_predictions(train, val)
    ranking = daily_prioritization(pd.concat([validation, history], ignore_index=True))
    tables = {
        "checks": pd.DataFrame(checks), "metrics": metrics,
        "probability_errors": probability_errors(validation),
        "reliability": reliability_table(validation), "thresholds": threshold_results,
        "score_alignment": pd.DataFrame(score_rows), "daily_prioritization": ranking,
        "brier_prior_corrected": brier,
        "reliability_prior_corrected": pd.concat(corrected_reliability, ignore_index=True),
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], text=True, capture_output=True)
    status = subprocess.run(["git", "-C", str(root), "status", "--short"], text=True, capture_output=True)
    code_paths = [Path(__file__), ROOT / "src/wildfirewatch/evaluation/audit.py", ROOT / "src/wildfirewatch/evaluation/calibration.py"]
    for name in ["model", "project", "data"]:
        inputs[f"config_{name}"] = root / "config" / f"{name}.yaml"
    manifest = {
        "commit": commit.stdout.strip(), "working_tree": status.stdout.splitlines(),
        "input_sha256": {str(path.relative_to(root)): file_hash(path) for path in inputs.values()},
        "audit_code_sha256": {str(path.relative_to(ROOT)): file_hash(path) for path in code_paths},
        "models": model_details, "tie_decimals": 12, "score_tolerance": 1e-12,
        "validation_rows_per_model": len(val), "validation_positives": int(val[TARGET].sum()),
        "prediction_start": str(val["date"].min().date()), "prediction_end": str(val["date"].max().date()),
        "test_evaluated": False,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    print(tables["checks"].to_string(index=False))
    print("\nBrier before and after undoing balanced weighting:")
    print(brier.round(6).to_string(index=False))
    print("\nDaily prioritization:")
    print(ranking[["model", "k", "precision", "recall", "lift_vs_random"]].to_string(index=False))
    print(f"\nAudit files: {output}")
    if not tables["checks"]["passed"].all():
        raise SystemExit("Audit found mismatches; inspect checks.csv before using the results.")


if __name__ == "__main__":
    main()

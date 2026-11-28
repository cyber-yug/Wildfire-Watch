"""Model-improvement experiments with expanding-window temporal cross-validation.

Test-set protection
-------------------
* Test rows (2023-2025) are dropped from the panel before anything else.
* Fire reports dated 2023-01-01 or later are dropped before any history or
  neighbour feature is built, so test-period outcomes cannot reach a feature.
* This script has no option to score the test years.

Stages
------
``cv``          Run experiments on the five training-period folds (2007-2020).
``validation``  Refit chosen experiments on 2007-2020 and score 2021-2022 once.

2006 is a burn-in year for every experiment: history features need at least
one earlier season, so 2006 rows are never used for fitting or scoring.

Usage::

    python scripts/14_model_experiments.py --stage cv --only A
    python scripts/14_model_experiments.py --stage validation --ids B07 B12
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfirewatch.evaluation.ranking import daily_topk  # noqa: E402
from wildfirewatch.features.engineered_features import (  # noqa: E402
    DRYNESS_FEATURES,
    HISTORY_FEATURES,
    NEIGHBOUR_FEATURES,
    add_engineered_features,
)
from wildfirewatch.models.input import load_approved_features  # noqa: E402
from wildfirewatch.utils.identifiers import pad_ats_trm  # noqa: E402

SEED = 42
TARGET = "reported_next_day"
LAST_DEV_YEAR = 2022
BURN_IN_YEAR = 2006
OUT = ROOT / "outputs" / "experiments"
FEATURE_CACHE = OUT / "dev_feature_panel.parquet"

FOLDS = [
    {"fold": 1, "train": (2007, 2010), "valid": (2011, 2012)},
    {"fold": 2, "train": (2007, 2012), "valid": (2013, 2014)},
    {"fold": 3, "train": (2007, 2014), "valid": (2015, 2016)},
    {"fold": 4, "train": (2007, 2016), "valid": (2017, 2018)},
    {"fold": 5, "train": (2007, 2018), "valid": (2019, 2020)},
]
FINAL = {"fold": 0, "train": (2007, 2020), "valid": (2021, 2022)}

BASE = load_approved_features()
CALENDAR = ["month", "doy", "sin_doy", "cos_doy"]
GROUPS = {
    "W": BASE,
    "D": DRYNESS_FEATURES,
    "H": HISTORY_FEATURES,
    "N": NEIGHBOUR_FEATURES,
    "C": CALENDAR,
}


def features_for(spec: str) -> list[str]:
    cols: list[str] = []
    for key in spec.split("+"):
        for col in GROUPS[key]:
            if col not in cols:
                cols.append(col)
    return cols


# ---------------------------------------------------------------- models
def build_model(kind: str, params: dict):
    p = dict(params)
    if kind == "lr":
        return Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=p.get("C", 1.0), class_weight=p.get("class_weight"),
                                         max_iter=3000, random_state=SEED)),
        ])
    if kind == "dt":
        return DecisionTreeClassifier(max_depth=p.get("max_depth", 8),
                                      min_samples_leaf=p.get("min_samples_leaf", 200),
                                      class_weight=p.get("class_weight"), random_state=SEED)
    if kind == "rf":
        return RandomForestClassifier(n_estimators=p.get("n_estimators", 300),
                                      max_depth=p.get("max_depth", 12),
                                      min_samples_leaf=p.get("min_samples_leaf", 100),
                                      max_features=p.get("max_features", "sqrt"),
                                      class_weight=p.get("class_weight"),
                                      n_jobs=-1, random_state=SEED)
    if kind == "hgb":
        return HistGradientBoostingClassifier(learning_rate=p.get("learning_rate", 0.05),
                                              max_iter=p.get("max_iter", 300),
                                              max_leaf_nodes=p.get("max_leaf_nodes", 15),
                                              min_samples_leaf=p.get("min_samples_leaf", 200),
                                              l2_regularization=p.get("l2_regularization", 1.0),
                                              class_weight=p.get("class_weight"),
                                              early_stopping=False, random_state=SEED)
    raise KeyError(kind)


def historical_rate_scores(train: pd.DataFrame, valid: pd.DataFrame) -> np.ndarray:
    """Township report rate on the fold's training rows, one pseudo-report at the pooled rate."""
    pooled = train[TARGET].mean()
    counts = train.groupby("TRM")[TARGET].agg(["sum", "size"])
    rate = (counts["sum"] + 1) / (counts["size"] + 1 / pooled)
    return valid["TRM"].map(rate).fillna(pooled).to_numpy()


def seasonal_scores(train: pd.DataFrame, valid: pd.DataFrame) -> np.ndarray:
    rates = train.groupby("month")[TARGET].mean()
    return valid["month"].map(rates).fillna(train[TARGET].mean()).to_numpy()


# ---------------------------------------------------------------- experiments
# kind "hist" / "seasonal" are fitted-on-train baselines with no features.
EXPERIMENTS: list[dict] = [
    {"id": "R01", "kind": "hist", "features": "", "params": {}, "note": "Historical township rate baseline"},
    {"id": "R02", "kind": "seasonal", "features": "", "params": {}, "note": "Seasonal month-rate baseline"},
    # Stage A: feature-group ablation with two fixed model settings.
    {"id": "A01", "kind": "lr", "features": "W", "params": {"C": 1.0, "class_weight": "balanced"},
     "note": "Original setup: 60 weather/calendar features, balanced LR"},
    {"id": "A02", "kind": "hgb", "features": "W", "params": {}, "note": "Original features"},
    {"id": "A03", "kind": "hgb", "features": "W+D", "params": {}, "note": "+ dryness"},
    {"id": "A04", "kind": "hgb", "features": "W+H", "params": {}, "note": "+ township history"},
    {"id": "A05", "kind": "hgb", "features": "W+H+N", "params": {}, "note": "+ history + neighbour"},
    {"id": "A06", "kind": "hgb", "features": "W+D+H+N", "params": {}, "note": "All groups"},
    {"id": "A07", "kind": "hgb", "features": "C+H+N", "params": {}, "note": "History + neighbour + calendar, no weather"},
    {"id": "A08", "kind": "hgb", "features": "C+D+H+N", "params": {}, "note": "Compact: calendar + dryness + history + neighbour"},
    {"id": "A09", "kind": "lr", "features": "W+D+H+N", "params": {"C": 1.0}, "note": "All groups, LR"},
    {"id": "A10", "kind": "lr", "features": "C+D+H+N", "params": {"C": 1.0}, "note": "Compact, LR"},
    # Stage B: LR group ablation and regularisation on the compact set (A10 best in stage A).
    {"id": "B01", "kind": "lr", "features": "C+H", "params": {"C": 1.0}, "note": "LR history + calendar only"},
    {"id": "B02", "kind": "lr", "features": "C+H+N", "params": {"C": 1.0}, "note": "LR without dryness"},
    {"id": "B03", "kind": "lr", "features": "C+D+H", "params": {"C": 1.0}, "note": "LR without neighbour"},
    {"id": "B04", "kind": "lr", "features": "C+D+H+N", "params": {"C": 0.01}, "note": "Compact LR, strong L2"},
    {"id": "B05", "kind": "lr", "features": "C+D+H+N", "params": {"C": 0.1}, "note": "Compact LR, moderate L2"},
    {"id": "B06", "kind": "lr", "features": "C+D+H+N", "params": {"C": 1.0, "class_weight": "balanced"},
     "note": "Compact LR, balanced weights"},
    {"id": "B07", "kind": "lr", "features": "C+D+H+N", "params": {"C": 1.0, "class_weight": {0: 1, 1: 10}},
     "note": "Compact LR, moderate weight 10"},
    # Stage B: tree models with stronger regularisation on the compact set.
    {"id": "B10", "kind": "hgb", "features": "C+D+H+N",
     "params": {"learning_rate": 0.03, "max_iter": 200, "max_leaf_nodes": 7, "min_samples_leaf": 500, "l2_regularization": 10.0},
     "note": "HGB shallow, strong regularisation"},
    {"id": "B11", "kind": "hgb", "features": "C+D+H+N",
     "params": {"learning_rate": 0.03, "max_iter": 150, "max_leaf_nodes": 4, "min_samples_leaf": 1000, "l2_regularization": 10.0},
     "note": "HGB stumps-ish, very strong regularisation"},
    {"id": "B12", "kind": "hgb", "features": "C+D+H+N",
     "params": {"learning_rate": 0.03, "max_iter": 200, "max_leaf_nodes": 7, "min_samples_leaf": 500, "l2_regularization": 10.0,
                "class_weight": "balanced"},
     "note": "HGB shallow, balanced weights"},
    {"id": "B13", "kind": "hgb", "features": "C+D+H",
     "params": {"learning_rate": 0.03, "max_iter": 200, "max_leaf_nodes": 7, "min_samples_leaf": 500, "l2_regularization": 10.0},
     "note": "HGB shallow, no neighbour/regional"},
    {"id": "B20", "kind": "rf", "features": "C+D+H+N",
     "params": {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 200, "max_features": "sqrt"},
     "note": "RF regularised, unweighted"},
    {"id": "B21", "kind": "rf", "features": "C+D+H+N",
     "params": {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 200, "max_features": "sqrt",
                "class_weight": "balanced_subsample"},
     "note": "RF regularised, balanced subsample"},
    {"id": "B30", "kind": "dt", "features": "C+D+H+N", "params": {"max_depth": 5, "min_samples_leaf": 500},
     "note": "DT shallow, unweighted"},
]


def load_dev_panel(rebuild: bool = False) -> pd.DataFrame:
    if FEATURE_CACHE.exists() and not rebuild:
        return pd.read_parquet(FEATURE_CACHE)
    panel = pd.read_parquet(ROOT / "data/processed/ml/township_day_dataset.parquet")
    panel = panel[panel["split"].isin(["train", "validation"])].copy()
    assert panel["date"].dt.year.max() <= LAST_DEV_YEAR
    weather = pd.read_parquet(ROOT / "data/processed/weather/study_area_full_township_daily_weather.parquet")
    weather["date"] = pd.to_datetime(weather["date"])
    weather = weather[weather["date"].dt.year <= LAST_DEV_YEAR]
    fires = pd.read_csv(ROOT / "data/interim/wildfires_with_township_assignment.csv",
                        usecols=["TRM", "reported_datetime", "latitude", "longitude"],
                        dtype={"TRM": "string"}, low_memory=False)
    report = pd.to_datetime(fires["reported_datetime"], errors="coerce")
    fires = fires[report < pd.Timestamp(LAST_DEV_YEAR + 1, 1, 1)]
    cents = pd.read_csv(ROOT / "data/processed/spatial/final_study_area_townships.csv", dtype={"TRM": "string"})
    out = add_engineered_features(panel, weather, fires, cents)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(FEATURE_CACHE, index=False)
    return out


def score_fold(exp: dict, data: pd.DataFrame, fold: dict) -> tuple[dict, pd.DataFrame]:
    years = data["year"]
    train = data[years.between(*fold["train"])]
    valid = data[years.between(*fold["valid"])].copy()
    start = time.perf_counter()
    if exp["kind"] == "hist":
        valid["score"] = historical_rate_scores(train, valid)
    elif exp["kind"] == "seasonal":
        valid["score"] = seasonal_scores(train, valid)
    else:
        cols = features_for(exp["features"])
        model = build_model(exp["kind"], exp["params"])
        model.fit(train[cols], train[TARGET].astype(int))
        valid["score"] = model.predict_proba(valid[cols])[:, 1]
    y = valid[TARGET].astype(int)
    row = {
        "id": exp["id"], "fold": fold["fold"],
        "train_years": f"{fold['train'][0]}-{fold['train'][1]}",
        "valid_years": f"{fold['valid'][0]}-{fold['valid'][1]}",
        "train_positives": int(train[TARGET].sum()), "valid_positives": int(y.sum()),
        "average_precision": average_precision_score(y, valid["score"]),
        "brier": brier_score_loss(y, valid["score"]),
        "mean_score": float(valid["score"].mean()),
        "seconds": time.perf_counter() - start,
    }
    row.update(daily_topk(valid, "score"))
    return row, valid[["TRM", "date", "year", TARGET, "score"]].assign(id=exp["id"])


def summarise(exp: dict, folds: pd.DataFrame, reference: pd.DataFrame | None) -> dict:
    n_features = len(features_for(exp["features"])) if exp["features"] else 0
    row = {
        "id": exp["id"], "date": date.today().isoformat(), "model": exp["kind"],
        "feature_groups": exp["features"] or "-", "n_features": n_features,
        "params": json.dumps(exp["params"], sort_keys=True), "n_folds": len(folds),
        "note": exp["note"],
    }
    for metric in ["average_precision", "recall_at_5", "recall_at_10", "recall_at_20", "precision_at_10", "brier"]:
        row[f"{metric}_mean"] = folds[metric].mean()
        row[f"{metric}_std"] = folds[metric].std(ddof=1) if len(folds) > 1 else np.nan
    row["recall_at_10_min"] = folds["recall_at_10"].min()
    row["random_recall_at_10_mean"] = folds["random_recall_at_10"].mean()
    if reference is not None and exp["id"] != "R01":
        joined = folds.set_index("fold")["recall_at_10"] - reference.set_index("fold")["recall_at_10"]
        row["folds_beating_hist_r10"] = int((joined > 1e-9).sum())
        row["mean_gain_vs_hist_r10"] = float(joined.mean())
    row["seconds_total"] = folds["seconds"].sum()
    return row


def run(stage: str, ids: list[str] | None, only: str | None, rebuild: bool) -> None:
    data = load_dev_panel(rebuild)
    data = data[data["year"] > BURN_IN_YEAR].reset_index(drop=True)
    assert data["year"].max() <= LAST_DEV_YEAR and "test" not in set(data["split"])
    selected = [e for e in EXPERIMENTS
                if (ids is None or e["id"] in ids) and (only is None or e["id"].startswith(only) or e["kind"] in {"hist", "seasonal"})]
    folds = FOLDS if stage == "cv" else [FINAL]
    tag = "cv" if stage == "cv" else "validation"
    OUT.mkdir(parents=True, exist_ok=True)
    fold_path, log_path = OUT / f"{tag}_fold_metrics.csv", OUT / f"{tag}_experiment_log.csv"
    fold_log = pd.read_csv(fold_path) if fold_path.exists() else pd.DataFrame()
    exp_log = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
    pred_dir = OUT / f"{tag}_predictions"
    pred_dir.mkdir(exist_ok=True)

    for exp in selected:
        cols = features_for(exp["features"]) if exp["features"] else []
        if cols and data[cols].isna().any().any():
            raise ValueError(f"{exp['id']}: missing feature values after burn-in")
        rows, preds = [], []
        for fold in folds:
            row, pred = score_fold(exp, data, fold)
            rows.append(row)
            preds.append(pred)
        frame = pd.DataFrame(rows)
        pd.concat(preds).to_parquet(pred_dir / f"{exp['id']}.parquet", index=False)
        if not fold_log.empty:
            fold_log = fold_log[fold_log["id"] != exp["id"]]
        fold_log = pd.concat([fold_log, frame], ignore_index=True)
        ref = fold_log[fold_log["id"] == "R01"] if "R01" in set(fold_log.get("id", [])) else None
        summary = summarise(exp, frame, ref)
        if not exp_log.empty:
            exp_log = exp_log[exp_log["id"] != exp["id"]]
        exp_log = pd.concat([exp_log, pd.DataFrame([summary])], ignore_index=True)
        fold_log.to_csv(fold_path, index=False)
        exp_log.to_csv(log_path, index=False)
        print(f"{exp['id']:>4} {exp['kind']:>8} {exp['features'] or '-':>10}  "
              f"AP={summary['average_precision_mean']:.4f}±{summary['average_precision_std'] if len(folds) > 1 else 0:.4f}  "
              f"R@10={summary['recall_at_10_mean']:.3f} (min {summary['recall_at_10_min']:.3f})  "
              f"R@5={summary['recall_at_5_mean']:.3f} R@20={summary['recall_at_20_mean']:.3f}  "
              f"beats_hist={summary.get('folds_beating_hist_r10', '-')}  {summary['seconds_total']:.0f}s",
              flush=True)


def freeze(exp_id: str) -> None:
    """Refit one experiment on 2007-2020 exactly as in the validation stage and save it.

    The saved model is the one that produced the 2021-2022 validation scores.
    Nothing here reads or scores the test years.
    """
    import hashlib

    import joblib

    exp = next(e for e in EXPERIMENTS if e["id"] == exp_id)
    data = load_dev_panel()
    data = data[data["year"] > BURN_IN_YEAR]
    train = data[data["year"].between(*FINAL["train"])]
    cols = features_for(exp["features"])
    model = build_model(exp["kind"], exp["params"]).fit(train[cols], train[TARGET].astype(int))
    dest = ROOT / "models" / "experiments"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"final_candidate_{exp_id}.joblib"
    joblib.dump({"model": model, "features": cols, "target": TARGET, "experiment": exp, "random_seed": SEED}, path)
    spec = {
        "experiment": exp, "features": cols, "n_features": len(cols),
        "train_years": list(FINAL["train"]), "burn_in_year": BURN_IN_YEAR,
        "train_rows": int(len(train)), "train_positives": int(train[TARGET].sum()),
        "ranking_strategy": "alert budget: 10 x number of prediction days, highest scores across all township-days",
        "joblib_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "frozen_on": date.today().isoformat(),
    }
    (dest / f"final_candidate_{exp_id}.json").write_text(json.dumps(spec, indent=2, default=str), encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--freeze", metavar="ID", help="Refit one experiment on 2007-2020 and save it")
    parser.add_argument("--stage", choices=["cv", "validation"], default="cv")
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--only", help="Run experiments whose id starts with this prefix (plus baselines)")
    parser.add_argument("--rebuild-features", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze(args.freeze)
    else:
        run(args.stage, args.ids, args.only, args.rebuild_features)

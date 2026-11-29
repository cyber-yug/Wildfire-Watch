"""Final evaluation of B10 with its fixed alert cutoff, run once on the test years.

The default is a dry run on 2021-2022 through the same code. The test years are
scored only with ``--mode test --confirm-final-test``, after the team agrees on
the model, the cutoff and the comparison. The first test run writes
``models/experiments/final_test_lock.json``; another one needs --rerun-reason.

Frozen before the test (docs/model_experiments.md, Sections 4b and 5):

* The cutoff that gave 10 alerts a day on 2018-2020 with B10 fitted on 2007-2017.
  The script stops if it can't get the same cutoff again.
* The years the scored B10 is fitted on (``model_years``). Section 4b uses the
  same 2007-2017 model. If the team picks the 2007-2020 refit, change only that.
* Alert when score >= cutoff. The number of alerts is an output, and the
  historical list is given the same number.
* Thresholds for F1 come from 2021-2022.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfirewatch.evaluation.alert_budget import budget_selection
from wildfirewatch.evaluation.audit import KEYS, TARGET
from wildfirewatch.evaluation.final_evaluation import (
    MODES, alert_results, check_cutoff, check_lock, check_rows, check_same_features, check_same_scores, list_years,
    max_f1_threshold, plot_curves, score_summary, scored_years, threshold_rows, topk_by_year, uses_balanced_weights, write_lock,
)
from wildfirewatch.evaluation.hybrid_ranking import paired_day_bootstrap
from wildfirewatch.evaluation.priority_diagnostics import selection_weights
from wildfirewatch.evaluation.ranking import cutoff_selection
from wildfirewatch.features.engineered_features import add_engineered_features
from wildfirewatch.utils.paths import model_config

FROZEN = {"model": "B10", "cutoff_fit_years": (2007, 2017), "cutoff_years": (2018, 2020), "per_day": 10,
          "cutoff": 0.007222157351, "model_years": (2007, 2017)}
TRAINED = {"logistic_regression": "Logistic regression", "decision_tree": "Decision tree",
           "random_forest": "Random forest", "baseline": "Seasonal baseline"}
LOCK = ROOT / "models/experiments/final_test_lock.json"
# Everything the result depends on. New files count too, so the commit in the manifest is the code that ran.
MUST_BE_COMMITTED = ("src", "scripts", "config", "models/trained")
EXPERIMENTS = ROOT / "scripts/15_model_experiments.py"


def load_experiments():
    if not EXPERIMENTS.exists():
        raise SystemExit(f"{EXPERIMENTS} is needed for B10 and its features")
    spec = importlib.util.spec_from_file_location("model_experiments", EXPERIMENTS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_panel(last_year: int) -> pd.DataFrame:
    """Township-days with B10's features, using nothing dated after ``last_year``.

    Same steps as ``load_dev_panel`` in script 15. Each feature still uses only
    reports and weather up to its own day.
    """
    panel = pd.read_parquet(ROOT / "data/processed/ml/township_day_dataset.parquet")
    panel = panel[pd.to_datetime(panel["date"]).dt.year <= last_year].copy()
    weather = pd.read_parquet(ROOT / "data/processed/weather/study_area_full_township_daily_weather.parquet")
    weather["date"] = pd.to_datetime(weather["date"])
    weather = weather[weather["date"].dt.year <= last_year]
    fires = pd.read_csv(ROOT / "data/interim/wildfires_with_township_assignment.csv",
                        usecols=["TRM", "reported_datetime", "latitude", "longitude"],
                        dtype={"TRM": "string"}, low_memory=False)
    report = pd.to_datetime(fires["reported_datetime"], errors="coerce")
    fires = fires[report < pd.Timestamp(last_year + 1, 1, 1)]
    if report[report < pd.Timestamp(last_year + 1, 1, 1)].max().year != last_year:
        raise ValueError(f"Fire reports stop before {last_year}, so recent-fire features would be wrong")
    cents = pd.read_csv(ROOT / "data/processed/spatial/final_study_area_townships.csv", dtype={"TRM": "string"})
    return add_engineered_features(panel, weather, fires, cents)


def years(data: pd.DataFrame, period: tuple[int, int]) -> pd.DataFrame:
    return data.loc[data["date"].dt.year.between(*period)].reset_index(drop=True)


def positive_score(model, frame: pd.DataFrame, columns: list[str]):
    return model.predict_proba(frame[columns])[:, list(model.classes_).index(1)]


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], text=True, capture_output=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=MODES, default="validation")
    parser.add_argument("--confirm-final-test", action="store_true", help="Required with --mode test")
    parser.add_argument("--rerun-reason", help="Required to score the test years a second time")
    parser.add_argument("--saved-model", type=Path, help="Use this saved B10 instead of refitting it")
    args = parser.parse_args()
    testing, previous = args.mode == "test", []
    if testing:
        if not args.confirm_final_test:
            raise SystemExit("Scoring the test years needs --confirm-final-test, after the team agrees.")
        previous = check_lock(LOCK, args.rerun_reason)
        if not git("rev-parse", "HEAD"):
            raise SystemExit("The test run must start from the team's git repository.")
        changed = git("status", "--porcelain", "--", *MUST_BE_COMMITTED)
        if changed:
            raise SystemExit(f"Commit or remove these before the test run:\n{changed}")

    config = model_config()
    split, train_end = config["split"], int(config["split"]["train_end_year"])
    scored_period = scored_years(args.mode, split)
    experiments = load_experiments()
    recipe = {e["id"]: e for e in experiments.EXPERIMENTS}
    b10_columns = experiments.features_for(recipe["B10"]["features"])
    a01_columns = experiments.features_for(recipe["A01"]["features"])
    first = experiments.BURN_IN_YEAR + 1
    dev_period = (first, int(split["validation_end_year"]))

    data = load_panel(scored_period[1])
    if data["date"].dt.year.max() != scored_period[1]:
        raise ValueError(f"The panel must end in {scored_period[1]}")
    scored = years(data, scored_period)
    check_rows(scored, split["expected"][args.mode])
    all_columns = list(dict.fromkeys([*b10_columns, *a01_columns]))
    if years(data, (first, scored_period[1]))[all_columns].isna().any().any():
        raise ValueError("Missing feature values")
    if testing:
        check_same_features(years(load_panel(dev_period[1]), dev_period), years(data, dev_period), b10_columns)

    def fit(exp_id: str, columns: list[str], period: tuple[int, int]):
        frame = years(data, period)
        return experiments.build_model(recipe[exp_id]["kind"], recipe[exp_id]["params"]).fit(
            frame[columns], frame[TARGET].astype(int))

    # B10 and its cutoff. Both are fixed; this only confirms we have the agreed ones.
    cutoff_frame, saved_hash = years(data, FROZEN["cutoff_years"]), None
    b10 = fit("B10", b10_columns, FROZEN["cutoff_fit_years"])
    check_cutoff(positive_score(b10, cutoff_frame, b10_columns), cutoff_frame["date"].nunique(),
                 per_day=FROZEN["per_day"], frozen=FROZEN["cutoff"])
    if FROZEN["model_years"] != FROZEN["cutoff_fit_years"]:
        b10 = fit("B10", b10_columns, FROZEN["model_years"])
    if args.saved_model:
        payload = joblib.load(args.saved_model)
        if list(payload["features"]) != b10_columns:
            raise ValueError("The saved model uses different features")
        check_same_scores(positive_score(b10, cutoff_frame, b10_columns),
                          positive_score(payload["model"], cutoff_frame, b10_columns))
        b10, saved_hash = payload["model"], hashlib.sha256(args.saved_model.read_bytes()).hexdigest()

    # Comparison models, none of them fitted on 2021 or later. Each keeps the years it was
    # fitted on, because the Brier correction needs that model's own training rate.
    saved_years = (int(data["date"].dt.year.min()), train_end)
    models = {"B10": (b10, b10_columns, FROZEN["model_years"]),
              "A01 original LR": (fit("A01", a01_columns, (first, train_end)), a01_columns, (first, train_end))}
    for key, label in TRAINED.items():
        saved = joblib.load(ROOT / "models/trained" / f"{key}.joblib")
        models[label] = (saved["model"], list(saved["features"]), saved_years)
    validation = years(data, scored_years("validation", split))
    thresholds = {}
    for name, (model, columns, _) in models.items():
        thresholds[name] = {"max F1 on 2021-2022": max_f1_threshold(validation[TARGET], positive_score(model, validation, columns))}
    thresholds["B10"]["alert cutoff"] = FROZEN["cutoff"]
    list_periods = {f"history {a}-{b}": (a, b) for a, b in list_years(first, train_end, scored_period)}
    lists = {name: experiments.historical_rate_scores(years(data, period), scored) for name, period in list_periods.items()}

    def rate(period: tuple[int, int]) -> float:
        return float(years(data, period)[TARGET].mean())

    record = {
        "mode": args.mode, "model": "B10", "frozen": FROZEN, "scored_years": scored_period,
        "historical_lists": list(lists), "thresholds": thresholds, "saved_model_sha256": saved_hash,
        "refitted_from_recipe": saved_hash is None, "rerun_reason": args.rerun_reason,
        "noise_check": "paired bootstrap over prediction dates, 5000 resamples, seed 0",
        "commit": git("rev-parse", "HEAD"), "packages": {m.__name__: m.__version__ for m in (pd, joblib, sys.modules["sklearn"])},
        "sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__).resolve(), EXPERIMENTS, ROOT / "src/wildfirewatch/evaluation/final_evaluation.py",
            ROOT / "src/wildfirewatch/evaluation/ranking.py", ROOT / "src/wildfirewatch/features/engineered_features.py",
            *(ROOT / "models/trained" / f"{key}.joblib" for key in TRAINED))},
    }
    if testing:
        # Written before scoring, so a run that fails halfway still counts.
        write_lock(LOCK, previous, record)

    # ------------------------------------------------------------- scoring
    y = scored[TARGET].astype(int)
    scores = {name: positive_score(model, scored, columns) for name, (model, columns, _) in models.items()}
    metrics = pd.DataFrame(
        [score_summary(name, y, scores[name], train_rate=rate(period), balanced=uses_balanced_weights(model))
         for name, (model, _, period) in models.items()]
        + [score_summary(name, y, p, train_rate=rate(list_periods[name]), balanced=False) for name, p in lists.items()])
    confusion = pd.DataFrame([row for name in models for row in threshold_rows(name, y, scores[name], thresholds[name])])

    alert = cutoff_selection(scored, scores["B10"], FROZEN["cutoff"], model="B10 fixed cutoff")
    sent = int(alert["weight"].sum())
    if sent == 0:
        raise ValueError("The cutoff sent no alerts")
    n_days = scored["date"].nunique()
    same = {f"{name}, same alerts": budget_selection(scored, p, sent, model=f"{name}, same alerts") for name, p in lists.items()}
    ten = {f"{name}, 10 per day": budget_selection(scored, p, FROZEN["per_day"] * n_days, model=f"{name}, 10 per day")
           for name, p in lists.items()}
    alerts = alert_results(pd.concat([alert, *same.values(), *ten.values()], ignore_index=True))

    base = scored[[*KEYS, TARGET]]
    rankings = pd.concat([base.assign(model=name, probability=p) for name, p in {**scores, **lists}.items()], ignore_index=True)
    topk = topk_by_year(rankings)
    b10_top10 = selection_weights(rankings.loc[rankings["model"].eq("B10")]).assign(model="B10 top 10 per day")
    noise = pd.concat([
        *(paired_day_bootstrap(pd.concat([alert, part]), reference=name).assign(reference=name) for name, part in same.items()),
        *(paired_day_bootstrap(pd.concat([b10_top10, part]), reference=name).assign(reference=name) for name, part in ten.items()),
    ], ignore_index=True)

    predictions = base.assign(b10_alert=alert["weight"].to_numpy().astype(int), **scores, **lists)
    output = ROOT / "outputs/final_evaluation" / args.mode
    if testing:
        output = output / f"run_{len(previous) + 1}"
    output.mkdir(parents=True, exist_ok=True)
    tables = {"alerts": alerts, "noise_check": noise, "scores": metrics, "confusion": confusion, "daily_topk": topk}
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    predictions.to_parquet(output / "predictions.parquet", index=False)
    newest = list(lists)[-1]
    plot_curves(y, {"B10": scores["B10"], **{label: scores[label] for label in list(TRAINED.values())[:3]}, newest: lists[newest]},
                output / "pr_roc_curves.png", reference=newest,
                title=f"{'Test' if testing else 'Validation'} {scored_period[0]}-{scored_period[1]}: all township-days")
    record["alerts_sent"] = sent
    (output / "manifest.json").write_text(json.dumps(record, indent=2, default=str) + "\n")

    with pd.option_context("display.width", 240, "display.max_columns", 40):
        print(f"Mode: {args.mode} ({scored_period[0]}-{scored_period[1]}), B10 {FROZEN['model_years'][0]}-{FROZEN['model_years'][1]}, "
              f"cutoff {FROZEN['cutoff']:.6f}")
        print("\nAlerts (main result):")
        print(alerts.loc[alerts["year"].eq("all"), ["model", "alerts_per_day", "median_alerts_per_day", "max_alerts_per_day",
              "days_with_no_alerts", "hits", "missed", "recall", "precision"]].round(4).to_string(index=False))
        print("\nAgainst the historical list:")
        print(noise[["model", "reference", "net_hits", "ci_low", "ci_high"]].round(2).to_string(index=False))
        print("\nScores:")
        print(metrics.round(5).to_string(index=False))
        print("\nConfusion matrix:")
        print(confusion[["model", "rule", "threshold", "tp", "fp", "fn", "tn", "precision", "recall", "f1"]].round(5).to_string(index=False))
        print("\nDaily Top-K:")
        print(topk.loc[topk["year"].eq("all"), ["model", "k", "precision", "recall"]].round(4).to_string(index=False))
    print(f"\nFiles: {output}")
    if testing:
        print(f"Commit {LOCK.relative_to(ROOT)} so the team can see the test was used, and share the files above.")


if __name__ == "__main__":
    main()

"""Final evaluation of B10 with its fixed alert cutoff, run once on the test years.

The default is a dry run on 2021-2022 through the same code. The test years are
scored only with ``--mode test --confirm-final-test``, after the team agrees on
the model, the cutoff and the comparison. The first test run writes
``models/experiments/final_test_lock.json``. Another run needs --rerun-reason.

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
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfirewatch.evaluation.alert_budget import budget_selection
from wildfirewatch.evaluation.audit import KEYS, TARGET
from wildfirewatch.evaluation.final_evaluation import (
    MODES, alert_results, check_cutoff, check_lock, check_rows, check_same_features, check_same_scores, list_years,
    max_f1_threshold, plot_curves, score_summary, scored_years, threshold_rows, topk_by_year, uses_balanced_weights,
    write_lock,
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
EXPERIMENTS = ROOT / "scripts/15_model_experiments.py"
# Everything the result depends on. New files count too, so the commit in the manifest is the code that ran.
MUST_BE_COMMITTED = ("src", "scripts", "config", "models/trained")


def load_experiments():
    """Load script 15 as a module. Its file name starts with a number, so a normal import doesn't work."""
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
    known = report < pd.Timestamp(last_year + 1, 1, 1)
    fires = fires[known]
    if report[known].max().year != last_year:
        raise ValueError(f"Fire reports stop before {last_year}, so recent-fire features would be wrong")

    centroids = pd.read_csv(ROOT / "data/processed/spatial/final_study_area_townships.csv", dtype={"TRM": "string"})
    return add_engineered_features(panel, weather, fires, centroids)


def years(data: pd.DataFrame, period: tuple[int, int]) -> pd.DataFrame:
    return data.loc[data["date"].dt.year.between(*period)].reset_index(drop=True)


def report_rate(data: pd.DataFrame, period: tuple[int, int]) -> float:
    return float(years(data, period)[TARGET].mean())


def positive_score(model, frame: pd.DataFrame, columns: list[str]):
    return model.predict_proba(frame[columns])[:, list(model.classes_).index(1)]


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], text=True, capture_output=True).stdout.strip()


def check_test_is_allowed(args) -> list[dict]:
    """Checks that must pass before the test years are opened. Returns the earlier test runs."""
    if not args.confirm_final_test:
        raise SystemExit("Scoring the test years needs --confirm-final-test, after the team agrees.")
    previous = check_lock(LOCK, args.rerun_reason)
    if not git("rev-parse", "HEAD"):
        raise SystemExit("The test run must start from the team's git repository.")
    changed = git("status", "--porcelain", "--", *MUST_BE_COMMITTED)
    if changed:
        raise SystemExit(f"Commit or remove these before the test run:\n{changed}")
    return previous


def fit_model(experiments, recipe: dict, columns: list[str], frame: pd.DataFrame):
    model = experiments.build_model(recipe["kind"], recipe["params"])
    model.fit(frame[columns], frame[TARGET].astype(int))
    return model


def load_b10(experiments, recipe: dict, columns: list[str], data: pd.DataFrame, saved_path: Path | None):
    """Fit B10 and confirm it gives the agreed cutoff. Returns the model to score and the saved file's hash."""
    cutoff_rows = years(data, FROZEN["cutoff_years"])
    model = fit_model(experiments, recipe, columns, years(data, FROZEN["cutoff_fit_years"]))
    check_cutoff(positive_score(model, cutoff_rows, columns), cutoff_rows["date"].nunique(),
                 per_day=FROZEN["per_day"], frozen=FROZEN["cutoff"])

    if FROZEN["model_years"] != FROZEN["cutoff_fit_years"]:
        model = fit_model(experiments, recipe, columns, years(data, FROZEN["model_years"]))
    if saved_path is None:
        return model, None

    # A saved file is used only if it scores the same as the model fitted here.
    payload = joblib.load(saved_path)
    if list(payload["features"]) != columns:
        raise ValueError("The saved model uses different features")
    check_same_scores(positive_score(model, cutoff_rows, columns),
                      positive_score(payload["model"], cutoff_rows, columns))
    return payload["model"], file_hash(saved_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=MODES, default="validation")
    parser.add_argument("--confirm-final-test", action="store_true", help="Required with --mode test")
    parser.add_argument("--rerun-reason", help="Required to score the test years a second time")
    parser.add_argument("--saved-model", type=Path, help="Use this saved B10 instead of refitting it")
    args = parser.parse_args()
    testing = args.mode == "test"
    previous = []
    if testing:
        previous = check_test_is_allowed(args)

    split = model_config()["split"]
    train_end = int(split["train_end_year"])
    scored_period = scored_years(args.mode, split)
    experiments = load_experiments()
    recipes = {}
    for experiment in experiments.EXPERIMENTS:
        recipes[experiment["id"]] = experiment
    b10_columns = experiments.features_for(recipes["B10"]["features"])
    a01_columns = experiments.features_for(recipes["A01"]["features"])
    first = experiments.BURN_IN_YEAR + 1

    # Data up to the last scored year, and checks that it is complete.
    data = load_panel(scored_period[1])
    if data["date"].dt.year.max() != scored_period[1]:
        raise ValueError(f"The panel must end in {scored_period[1]}")
    scored = years(data, scored_period)
    check_rows(scored, split["expected"][args.mode])
    feature_columns = b10_columns + [c for c in a01_columns if c not in b10_columns]
    if years(data, (first, scored_period[1]))[feature_columns].isna().any().any():
        raise ValueError("Missing feature values")
    if testing:
        # Adding 2023-2025 must not change the features of the years we already used.
        dev_period = (first, int(split["validation_end_year"]))
        check_same_features(years(load_panel(dev_period[1]), dev_period), years(data, dev_period), b10_columns)

    # Models. None of them is fitted on 2021 or later. Each keeps the years it was
    # fitted on, because the Brier correction needs that model's own report rate.
    b10, saved_hash = load_b10(experiments, recipes["B10"], b10_columns, data, args.saved_model)
    training_years = (first, train_end)
    a01 = fit_model(experiments, recipes["A01"], a01_columns, years(data, training_years))
    models = [
        {"name": "B10", "model": b10, "columns": b10_columns, "years": FROZEN["model_years"]},
        {"name": "A01 original LR", "model": a01, "columns": a01_columns, "years": training_years},
    ]
    saved_years = (int(data["date"].dt.year.min()), train_end)
    for key, label in TRAINED.items():
        saved = joblib.load(ROOT / "models/trained" / f"{key}.joblib")
        models.append({"name": label, "model": saved["model"], "columns": list(saved["features"]), "years": saved_years})

    # Thresholds are chosen on 2021-2022, never on the test years.
    validation = years(data, scored_years("validation", split))
    thresholds = {}
    for m in models:
        validation_scores = positive_score(m["model"], validation, m["columns"])
        thresholds[m["name"]] = {"max F1 on 2021-2022": max_f1_threshold(validation[TARGET], validation_scores)}
    thresholds["B10"]["alert cutoff"] = FROZEN["cutoff"]

    # Historical township lists to compare with.
    lists, list_periods = {}, {}
    for period in list_years(first, train_end, scored_period):
        name = f"history {period[0]}-{period[1]}"
        lists[name] = experiments.historical_rate_scores(years(data, period), scored)
        list_periods[name] = period

    hashed_files = [Path(__file__).resolve(), EXPERIMENTS, ROOT / "src/wildfirewatch/evaluation/final_evaluation.py",
                    ROOT / "src/wildfirewatch/evaluation/ranking.py",
                    ROOT / "src/wildfirewatch/features/engineered_features.py"]
    for key in TRAINED:
        hashed_files.append(ROOT / "models/trained" / f"{key}.joblib")
    hashes = {}
    for path in hashed_files:
        hashes[str(path.relative_to(ROOT))] = file_hash(path)
    record = {
        "mode": args.mode, "model": "B10", "frozen": FROZEN, "scored_years": scored_period,
        "historical_lists": list(lists), "thresholds": thresholds, "saved_model_sha256": saved_hash,
        "refitted_from_recipe": saved_hash is None, "rerun_reason": args.rerun_reason,
        "noise_check": "paired bootstrap over prediction dates, 5000 resamples, seed 0",
        "commit": git("rev-parse", "HEAD"),
        "packages": {"pandas": pd.__version__, "joblib": joblib.__version__, "sklearn": sklearn.__version__},
        "sha256": hashes,
    }
    if testing:
        # Written before scoring, so a run that fails halfway still counts.
        write_lock(LOCK, previous, record)

    # From here on the scored years' labels are used.
    y = scored[TARGET].astype(int)
    scores, score_rows, confusion_rows = {}, [], []
    for m in models:
        p = positive_score(m["model"], scored, m["columns"])
        scores[m["name"]] = p
        score_rows.append(score_summary(m["name"], y, p, train_rate=report_rate(data, m["years"]),
                                        balanced=uses_balanced_weights(m["model"])))
        confusion_rows.extend(threshold_rows(m["name"], y, p, thresholds[m["name"]]))
    for name, p in lists.items():
        score_rows.append(score_summary(name, y, p, train_rate=report_rate(data, list_periods[name]), balanced=False))
    metrics = pd.DataFrame(score_rows)
    confusion = pd.DataFrame(confusion_rows)

    # Main result: B10's alerts against the historical list with the same number of alerts.
    alert = cutoff_selection(scored, scores["B10"], FROZEN["cutoff"], model="B10 fixed cutoff")
    sent = int(alert["weight"].sum())
    if sent == 0:
        raise ValueError("The cutoff sent no alerts")
    n_days = scored["date"].nunique()
    base = scored[[*KEYS, TARGET]]
    b10_top10 = selection_weights(base.assign(model="B10", probability=scores["B10"])).assign(model="B10 top 10 per day")
    selections, same_checks, ten_checks = [alert], [], []
    for name, p in lists.items():
        same_name = f"{name}, same alerts"
        ten_name = f"{name}, 10 per day"
        same = budget_selection(scored, p, sent, model=same_name)
        ten = budget_selection(scored, p, FROZEN["per_day"] * n_days, model=ten_name)
        selections.extend([same, ten])
        same_checks.append(paired_day_bootstrap(pd.concat([alert, same]), reference=same_name).assign(reference=same_name))
        ten_checks.append(paired_day_bootstrap(pd.concat([b10_top10, ten]), reference=ten_name).assign(reference=ten_name))
    alerts = alert_results(pd.concat(selections, ignore_index=True))
    noise = pd.concat(same_checks + ten_checks, ignore_index=True)

    # Daily Top-K for every model and list, and one table with all the scores.
    ranking_tables = []
    predictions = base.copy()
    predictions["b10_alert"] = alert["weight"].to_numpy().astype(int)
    for name, p in {**scores, **lists}.items():
        ranking_tables.append(base.assign(model=name, probability=p))
        predictions[name] = p
    topk = topk_by_year(pd.concat(ranking_tables, ignore_index=True))

    output = ROOT / "outputs/final_evaluation" / args.mode
    if testing:
        output = output / f"run_{len(previous) + 1}"
    output.mkdir(parents=True, exist_ok=True)
    tables = {"alerts": alerts, "noise_check": noise, "scores": metrics, "confusion": confusion, "daily_topk": topk}
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    predictions.to_parquet(output / "predictions.parquet", index=False)

    newest_list = list(lists)[-1]
    curves = {"B10": scores["B10"]}
    for label in ("Logistic regression", "Decision tree", "Random forest"):
        curves[label] = scores[label]
    curves[newest_list] = lists[newest_list]
    period_name = "Test" if testing else "Validation"
    plot_curves(y, curves, output / "pr_roc_curves.png", reference=newest_list,
                title=f"{period_name} {scored_period[0]}-{scored_period[1]}: all township-days")
    record["alerts_sent"] = sent
    (output / "manifest.json").write_text(json.dumps(record, indent=2, default=str) + "\n")

    with pd.option_context("display.width", 240, "display.max_columns", 40):
        print(f"Mode: {args.mode} ({scored_period[0]}-{scored_period[1]}), "
              f"B10 {FROZEN['model_years'][0]}-{FROZEN['model_years'][1]}, cutoff {FROZEN['cutoff']:.6f}")
        print("\nAlerts (main result):")
        alert_columns = ["model", "alerts_per_day", "median_alerts_per_day", "max_alerts_per_day",
                         "days_with_no_alerts", "hits", "missed", "recall", "precision"]
        print(alerts.loc[alerts["year"].eq("all"), alert_columns].round(4).to_string(index=False))
        print("\nAgainst the historical list:")
        print(noise[["model", "reference", "net_hits", "ci_low", "ci_high"]].round(2).to_string(index=False))
        print("\nScores:")
        print(metrics.round(5).to_string(index=False))
        print("\nConfusion matrix:")
        confusion_columns = ["model", "rule", "threshold", "tp", "fp", "fn", "tn", "precision", "recall", "f1"]
        print(confusion[confusion_columns].round(5).to_string(index=False))
        print("\nDaily Top-K:")
        print(topk.loc[topk["year"].eq("all"), ["model", "k", "precision", "recall"]].round(4).to_string(index=False))
    print(f"\nFiles: {output}")
    if testing:
        print(f"Commit {LOCK.relative_to(ROOT)} so the team can see the test was used, and share the files above.")


if __name__ == "__main__":
    main()

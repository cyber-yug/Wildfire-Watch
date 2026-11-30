"""Explain what the models rely on, using the validation years only.

1. The three original models (LR, DT, RF): shuffle one weather group at a time.
2. B10: shuffle its four feature groups, then look at single alerts. For each
   alert one group is replaced with typical values, to see how far the score
   moves and if the alert would still be sent.

B10, its cutoff and its features come from scripts 15 and 16, so this explains
the same model the final test will score. Nothing here reads 2023-2025.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfirewatch.evaluation.audit import TARGET
from wildfirewatch.evaluation.interpretation import (
    feature_groups, is_alert, logistic_coefficients_by_group, shuffle_groups, summarise_swaps, swap_groups,
    tree_first_split,
)
from wildfirewatch.evaluation.ranking import budget_cutoff

ORIGINAL_MODELS = {"logistic_regression": "Logistic regression", "decision_tree": "Decision tree",
                   "random_forest": "Random forest"}
VALIDATION_YEARS = (2021, 2022)
ALERT_LEVELS = (1, 2, 5, 10, 20)
OUTPUT = ROOT / "outputs/interpretation"


def load_script(name: str):
    """Load another script as a module. The file names start with a number, so a normal import doesn't work."""
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def explain_original_models(validation: pd.DataFrame):
    y = validation[TARGET].astype(int)
    tables = []
    for key, label in ORIGINAL_MODELS.items():
        saved = joblib.load(ROOT / "models/trained" / f"{key}.joblib")
        model = saved["model"]
        features = list(saved["features"])
        groups = feature_groups(features)
        table = shuffle_groups(model, validation[features], y, groups)
        table.insert(0, "model", label)
        tables.append(table)
        if key == "logistic_regression":
            coefficients = logistic_coefficients_by_group(model, features, groups)
        if key == "decision_tree":
            first_split = tree_first_split(model, features)
    return pd.concat(tables, ignore_index=True), coefficients, first_split


def pick_examples(rows: pd.DataFrame) -> pd.DataFrame:
    """Four cases chosen by fixed rules, so I can't pick the ones that look best."""
    hits = rows[rows["alert"] & (rows[TARGET] == 1)]
    false_alarms = rows[rows["alert"] & (rows[TARGET] == 0)]
    missed = rows[~rows["alert"] & (rows[TARGET] == 1)]
    cases = {
        "hit with the highest score": hits["score"].idxmax(),
        "hit in the township with the weakest history": hits["hist_log_rate_prior_years"].idxmin(),
        "false alarm with the highest score": false_alarms["score"].idxmax(),
        "missed report with the lowest score": missed["score"].idxmin(),
    }
    examples = rows.loc[list(cases.values())].copy()
    examples.insert(0, "case", list(cases.keys()))
    # The history and nearby features are stored as log(1 + count), so turn them back into counts.
    examples["report_days_last_365"] = np.expm1(examples["hist_log_reports_365d"]).round().astype(int)
    examples["fires_within_25km_last_7_days"] = np.expm1(examples["nbr_log_fires_7d"]).round().astype(int)
    examples["fires_within_75km_last_7_days"] = np.expm1(examples["reg_log_fires_7d"]).round().astype(int)
    return examples


def plot(importance: pd.DataFrame, reasons: pd.DataFrame, dest: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = importance[importance["group"] == "not shuffled"].iloc[0]
    shuffled = importance[importance["group"] != "not shuffled"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)

    panels = [("average_precision", "AP after shuffling the group", "{:.3f}"),
              ("hits", "Reports caught after shuffling the group", "{:.0f}")]
    for ax, (column, title, label) in zip(axes[:2], panels):
        bars = ax.barh(shuffled["group"], shuffled[column], color="#2a78d6", height=0.55)
        ax.bar_label(bars, labels=[label.format(v) for v in shuffled[column]], padding=3, fontsize=9)
        ax.axvline(base[column], color="#555555", linestyle="--", linewidth=1)
        ax.set_title(f"{title}\n(dashed line: not shuffled, {label.format(base[column])})", fontsize=11, loc="left")
        ax.set_xlim(0, base[column] * 1.2)

    hits = reasons[reasons["rows"] == "hits"].set_index("group")["share_decided"] * 100
    false_alarms = reasons[reasons["rows"] == "false alarms"].set_index("group")["share_decided"] * 100
    position = np.arange(len(shuffled))
    ax = axes[2]
    gray_bars = ax.barh(position - 0.2, false_alarms[shuffled["group"]], height=0.36, color="#9aa0a6", label="False alarms")
    orange_bars = ax.barh(position + 0.2, hits[shuffled["group"]], height=0.36, color="#eb6834", label="Hits")
    ax.bar_label(gray_bars, fmt="%.0f%%", padding=3, fontsize=9)
    ax.bar_label(orange_bars, fmt="%.0f%%", padding=3, fontsize=9)
    ax.set_yticks(position, shuffled["group"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of alerts")
    ax.set_title("Alerts that would not be sent\nif the group looked typical", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")

    for ax in axes:
        ax.invert_yaxis()
        ax.grid(axis="x", color="#e8e8e8", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("What B10 relies on (validation 2021-2022)", fontsize=13)
    fig.savefig(dest, dpi=200)
    plt.close(fig)


def main() -> None:
    final = load_script("16_final_evaluation.py")
    experiments = final.load_experiments()
    frozen = final.FROZEN

    data = final.load_panel(VALIDATION_YEARS[1])
    if data["date"].dt.year.max() > VALIDATION_YEARS[1]:
        raise ValueError("Test years must not be in this panel")
    validation = final.years(data, VALIDATION_YEARS)
    y = validation[TARGET].astype(int)

    original_importance, coefficients, first_split = explain_original_models(validation)

    # The same B10 as in the final test script.
    for experiment in experiments.EXPERIMENTS:
        if experiment["id"] == "B10":
            recipe = experiment
    columns = experiments.features_for(recipe["features"])
    fit_rows = final.years(data, frozen["model_years"])
    b10 = final.fit_model(experiments, recipe, columns, fit_rows)
    groups = feature_groups(columns)
    cutoff = frozen["cutoff"]

    b10_importance = shuffle_groups(b10, validation[columns], y, groups, cutoff=cutoff)

    # The same shuffle with fewer or more alerts a day. Each cutoff is set on the cutoff years, like the frozen one.
    cutoff_rows = final.years(data, frozen["cutoff_years"])
    cutoff_scores = b10.predict_proba(cutoff_rows[columns])[:, 1]
    level_tables = []
    for per_day in ALERT_LEVELS:
        level_cutoff = budget_cutoff(cutoff_scores, per_day * cutoff_rows["date"].nunique())
        table = shuffle_groups(b10, validation[columns], y, groups, cutoff=level_cutoff)
        table = table[["group", "alerts", "hits", "hits_sd"]]
        table.insert(0, "cutoff", level_cutoff)
        table.insert(0, "alerts_per_day_on_cutoff_years", per_day)
        level_tables.append(table)
    alert_levels = pd.concat(level_tables, ignore_index=True)

    # Single alerts: every township-day that got an alert or had a report.
    scores = b10.predict_proba(validation[columns])[:, 1]
    alert = is_alert(scores, cutoff)
    chosen = validation[alert | (y == 1)]
    swapped = swap_groups(b10, chosen[columns], fit_rows[columns], groups)
    rows = pd.concat([chosen, swapped], axis=1)
    rows["alert"] = is_alert(rows["score"], cutoff)
    for group in groups:
        rows[f"change from {group}"] = rows["score"] - rows[f"typical {group}"]

    outcomes = {
        "hits": rows[rows["alert"] & (rows[TARGET] == 1)],
        "false alarms": rows[rows["alert"] & (rows[TARGET] == 0)],
        "missed reports": rows[~rows["alert"] & (rows[TARGET] == 1)],
    }
    reason_tables = []
    for name, part in outcomes.items():
        table = summarise_swaps(part, groups, cutoff)
        table.insert(0, "rows", name)
        reason_tables.append(table)
    reasons = pd.concat(reason_tables, ignore_index=True)

    change_columns = [f"change from {group}" for group in groups]
    examples = pick_examples(rows)[["case", "date", "TRM", TARGET, "score", "alert", *change_columns,
                                    "report_days_last_365", "fires_within_25km_last_7_days",
                                    "fires_within_75km_last_7_days", "dry_run_days"]]

    # How spread out the alerts are over the 76 townships.
    alerts = rows[rows["alert"]]
    per_township = alerts.groupby("TRM").size().sort_values(ascending=False)
    missed = outcomes["missed reports"]
    spread = {
        "alerts": int(len(alerts)), "townships_with_an_alert": int(len(per_township)),
        "townships_in_study_area": int(validation["TRM"].nunique()),
        "share_of_alerts_in_10_busiest_townships": float(per_township.head(10).sum() / len(alerts)),
        "townships_alerted_on_more_than_half_the_days": int((per_township > validation["date"].nunique() / 2).sum()),
        "missed_reports": int(len(missed)),
        "missed_reports_in_townships_never_alerted": int((~missed["TRM"].isin(per_township.index)).sum()),
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    tables = {"original_models_shuffle": original_importance, "logistic_coefficients_by_group": coefficients,
              "b10_shuffle": b10_importance, "b10_shuffle_by_alert_level": alert_levels,
              "b10_alert_reasons": reasons, "b10_examples": examples}
    for name, table in tables.items():
        table.to_csv(OUTPUT / f"{name}.csv", index=False)
    plot(b10_importance, reasons, OUTPUT / "b10_interpretation.png")
    summary = {"rows": "validation 2021-2022 only", "test_evaluated": False, "b10_fit_years": frozen["model_years"],
               "cutoff": cutoff, "decision_tree_first_split": first_split, "alert_spread": spread,
               "shuffle_repeats": 10, "reference_rows_for_swaps": 100, "seed": 0}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print("Original models, drop in ROC-AUC when a group is shuffled:")
        base = original_importance[original_importance["group"] == "not shuffled"].set_index("model")["roc_auc"]
        shuffled = original_importance[original_importance["group"] != "not shuffled"].copy()
        shuffled["drop"] = shuffled["model"].map(base) - shuffled["roc_auc"]
        print(shuffled.pivot(index="group", columns="model", values="drop").round(3).to_string())
        print("\nLogistic regression coefficients by group:")
        print(coefficients.round(3).to_string(index=False))
        print(f"\nDecision tree first split: {first_split['feature']} at {first_split['threshold']:.2f}")
        print("\nB10 after shuffling one group (10 repeats):")
        print(b10_importance.round(4).to_string(index=False))
        print("\nB10 reports caught after shuffling, by alerts per day:")
        print(alert_levels.pivot(index="alerts_per_day_on_cutoff_years", columns="group", values="hits")
              [["not shuffled", *groups]].round(1).to_string())
        print("\nB10 single alerts, one group replaced with typical values:")
        print(reasons.round(4).to_string(index=False))
        print("\nExamples:")
        print(examples.round(4).to_string(index=False))
        print("\nAlert spread:", spread)
    print(f"\nFiles: {OUTPUT}")


if __name__ == "__main__":
    main()

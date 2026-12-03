"""Historical township risk + weather: choose the weather weight, then check validation once.

1. Fit temporary LR/DT/RF models on 2006-2017 and choose each weather weight on
   2018-2020 (Recall@10). Validation years are not used for this choice.
2. Apply the chosen weights to the saved models' 2021-2022 scores, with
   township rates from 2006-2020.
3. Track what each change gains and loses against the historical Top-10, the
   townships with no training reports, and repeated selections with no report.

Saved models are not changed and the test years are never read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfirewatch.evaluation.audit import (
    KEYS, TARGET, daily_prioritization, historical_predictions, prepare_predictions,
)
from wildfirewatch.evaluation.hybrid_ranking import (
    DEFAULT_WEIGHTS, WEATHER_MODELS, choose_weather_weight, hybrid_scores,
    inner_selection_data, paired_day_bootstrap, run_summary, smoothed_township_rates,
    swap_breakdown, weight_curve, within_day_weather_signal,
)
from wildfirewatch.evaluation.priority_diagnostics import (
    HISTORY, history_group_results, selection_weights, swap_comparison,
    township_results, yearly_results,
)
from wildfirewatch.models.decision_tree import build_decision_tree
from wildfirewatch.models.input import load_approved_features, load_modeling_dataset
from wildfirewatch.models.logistic_regression import build_logistic_regression
from wildfirewatch.models.random_forest import build_random_forest
from wildfirewatch.utils.identifiers import pad_ats_trm
from wildfirewatch.utils.paths import model_config

BUILDERS = {
    "logistic_regression": build_logistic_regression,
    "decision_tree": build_decision_tree,
    "random_forest": build_random_forest,
}
LABELS = {
    "logistic_regression": "Logistic regression",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
}
COLORS = {"logistic_regression": "#BB7447", "decision_tree": "#3D768A", "random_forest": "#796DA4"}


def hybrid_name(model: str) -> str:
    return f"history+{model}"


def summary_table(topk, swaps, groups, townships, yearly, chosen, noise, runs_detail) -> pd.DataFrame:
    recall = topk.pivot(index="model", columns="k", values="recall").add_prefix("recall_at_")
    precision = topk.loc[topk["k"].eq(10)].set_index("model")["precision"].rename("precision_at_10")
    swap = swaps.set_index("model")[["gained_positives", "lost_positives", "net_positives"]]
    ci = noise.set_index("model")[["ci_low", "ci_high", "share_below_zero"]].add_prefix("net_")
    no_history = groups.loc[groups["history_group"].eq("no_training_reports")].set_index("model")
    runs = townships.groupby("model")[["certain_no_report_run", "possible_no_report_run"]].max()
    spread = runs_detail.set_index("model").drop(columns="longest_run")
    years = yearly.pivot(index="model", columns="year", values="recall").add_prefix("recall_at_10_")
    table = pd.concat([recall, precision, swap, ci, runs, spread, years], axis=1)
    table["no_history_hits"] = no_history["expected_hits"]
    table["no_history_positives"] = no_history["positives"]
    weights = {hybrid_name(row.weather_model): row.weather_weight for row in chosen.itertuples()}
    table.insert(0, "weather_weight", pd.Series(weights))
    order = [HISTORY, *[hybrid_name(m) for m in WEATHER_MODELS], *WEATHER_MODELS]
    return table.reindex(order).rename_axis("ranking").reset_index()


def plot(inner_curve, validation_curve, chosen, summary, output: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(11, 13), constrained_layout=True)
    weights = list(DEFAULT_WEIGHTS)
    x = np.arange(len(weights))
    for model in WEATHER_MODELS:
        for curve, style, period in ((inner_curve, "--", "2018–20 (choose)"), (validation_curve, "-", "2021–22 (check)")):
            part = curve.loc[curve["weather_model"].eq(model) & curve["k"].eq(10)].set_index("weather_weight").reindex(weights)
            axes[0].plot(x, part["recall"] * 100, style, color=COLORS[model], marker="o", markersize=3,
                         label=f"{LABELS[model]}, {period}")
        w = chosen.loc[chosen["weather_model"].eq(model), "weather_weight"].iloc[0]
        axes[0].axvline(weights.index(w), color=COLORS[model], linewidth=0.8, alpha=0.5)
    axes[0].axhline(100 * 10 / 76, color="#555555", linestyle=":", linewidth=1, label="Random (13.16%)")
    axes[0].set(xticks=x, xticklabels=[f"{w:g}" for w in weights], ylim=(0, 80),
                xlabel="Weather weight (0 = historical ranking only)", ylabel="Recall@10 (%)",
                title="1. Does adding weather to the historical ranking help? (vertical lines = chosen on 2018–20)")
    axes[0].legend(ncol=2, fontsize=8, loc="lower left", framealpha=0.95, edgecolor="none")

    compared = summary.set_index("ranking").drop(index=HISTORY)
    labels = [f"History + {LABELS[r.split('+')[1]]}" if r.startswith("history+") else f"{LABELS[r]} only"
              for r in compared.index]
    y = np.arange(len(compared))
    gained = axes[1].barh(y, compared["gained_positives"], color="#47784E", label="Gained")
    lost = axes[1].barh(y, -compared["lost_positives"], color="#B65753", label="Lost")
    axes[1].bar_label(gained, fmt="%.1f", padding=4)
    axes[1].bar_label(lost, fmt="%.1f", padding=4)
    axes[1].axvline(0, color="#555555", linewidth=1)
    axes[1].set(yticks=y, yticklabels=labels, xlim=(-110, 25),
                xlabel="Positive township-days gained / lost versus historical Top-10 (2021–22)",
                title="2. What do the changes gain and lose?")
    axes[1].legend(loc="lower right", frameon=False)

    runs = summary.set_index("ranking")[["certain_no_report_run", "possible_no_report_run"]]
    all_labels = ["Historical rate", *labels]
    y = np.arange(len(runs))
    axes[2].hlines(y, runs.iloc[:, 0], runs.iloc[:, 1], color="#796DA4", linewidth=4)
    axes[2].scatter(runs.iloc[:, 0], y, color="#3D768A", s=55, label="Unavoidable with any tie choice")
    axes[2].scatter(runs.iloc[:, 1], y, color="#796DA4", s=25, label="Possible with some tie choices")
    for i, (lo, hi) in enumerate(runs.itertuples(index=False, name=None)):
        axes[2].text(hi + 4, i, str(int(lo)) if lo == hi else f"{int(lo)}–{int(hi)}", va="center")
    axes[2].set(yticks=y, yticklabels=all_labels, xlim=(0, 200),
                xlabel="Longest consecutive selected days with no next-day report, at one township",
                title="3. How long does one township stay selected without a report?")
    axes[2].legend(loc="upper right", frameon=False, fontsize=9)
    fig.suptitle("Historical township risk with weather changing the daily Top-10", fontsize=15)
    fig.savefig(output / "hybrid_ranking.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--fit-end-year", type=int, default=2017,
                        help="Temporary weather models use years up to this one; the weight is chosen on the rest of the training years")
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = args.output_dir or root / "outputs/hybrid_ranking"
    train_end = int(model_config()["split"]["train_end_year"])

    # Step 1: choose each weight inside the training years only.
    dataset = load_modeling_dataset()
    features = load_approved_features()
    dataset["date"] = pd.to_datetime(dataset["date"])
    dataset["TRM"] = pad_ats_trm(dataset["TRM"])
    dataset = dataset.loc[dataset["date"].dt.year <= train_end]
    fit, select, inner_scores = inner_selection_data(
        dataset, features, BUILDERS,
        fit_end_year=args.fit_end_year, selection_end_year=train_end, train_end_year=train_end,
    )
    inner_rates = smoothed_township_rates(fit)
    inner_curve = pd.concat([
        weight_curve(select, inner_rates, within_day_weather_signal(select, inner_scores[m]), weather_model=m)
        for m in WEATHER_MODELS
    ], ignore_index=True)
    chosen = choose_weather_weight(inner_curve, k=10)
    print("Weights chosen on", f"{args.fit_end_year + 1}-{train_end}:")
    print(chosen.to_string(index=False))

    # Step 2: apply them once to the saved models' validation scores.
    source = root / "outputs/predictions/validation_predictions.csv"
    predictions = prepare_predictions(pd.read_csv(source, dtype={"TRM": "string"}, converters={"probability": float}))
    reference = predictions.loc[predictions["model"].eq("baseline")]
    train = reference.loc[reference["split"].eq("train")]
    val = reference.loc[reference["split"].eq("validation")]
    rates = smoothed_township_rates(train)
    validation = predictions.loc[predictions["split"].eq("validation") & predictions["model"].isin(WEATHER_MODELS)]
    columns = ["model", *KEYS, TARGET, "probability"]
    rankings = [historical_predictions(train, val)[columns], validation[columns]]
    curves, signals = [], {}
    for model in WEATHER_MODELS:
        part = validation.loc[validation["model"].eq(model)].reset_index(drop=True)
        signal = within_day_weather_signal(part, part["probability"])
        signals[model] = part[KEYS].assign(weather_signal=signal.to_numpy())
        weight = float(chosen.loc[chosen["weather_model"].eq(model), "weather_weight"].iloc[0])
        rankings.append(part[[*KEYS, TARGET]].assign(
            model=hybrid_name(model), probability=hybrid_scores(part, rates, signal, weight)
        )[columns])
        curves.append(weight_curve(part, rates, signal, weather_model=model))
    combined = pd.concat(rankings, ignore_index=True)
    validation_curve = pd.concat(curves, ignore_index=True)

    # Step 3: the three things to track.
    topk = daily_prioritization(combined, (5, 10, 20))
    selected = selection_weights(combined, k=10)
    swaps, detail = swap_comparison(selected)
    groups = history_group_results(selected, train)
    townships = township_results(selected, train)
    yearly = yearly_results(selected)
    # Checks a skeptical reader would ask for: is the difference bigger than noise,
    # when do the changes happen, and how repetitive is each list overall?
    noise = paired_day_bootstrap(selected)
    runs_detail = run_summary(townships)
    breakdowns: dict[str, list[pd.DataFrame]] = {}
    for model in WEATHER_MODELS:
        name = hybrid_name(model)
        if not detail.loc[detail["model"].eq(name), "added_selection_mass"].gt(0).any():
            continue
        parts = swap_breakdown(detail.loc[detail["model"].eq(name)], signals[model], rates)
        for key, table in parts.items():
            breakdowns.setdefault(key, []).append(table.assign(ranking=name))
    summary = summary_table(topk, swaps, groups, townships, yearly, chosen, noise, runs_detail)

    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "chosen_weights": chosen, "selection_curve_2018_2020": inner_curve,
        "validation_curve_diagnostic": validation_curve, "summary": summary,
        "daily_topk": topk, "swaps_top10": swaps, "history_groups_top10": groups,
        "townships_top10": townships, "yearly_top10": yearly,
        "noise_check_top10": noise, "runs_summary_top10": runs_detail,
        **{f"swaps_{key}": pd.concat(parts, ignore_index=True) for key, parts in breakdowns.items()},
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    plot(inner_curve, validation_curve, chosen, summary, output)
    inputs = [source, Path(__file__), ROOT / "src/wildfirewatch/evaluation/hybrid_ranking.py"]
    manifest = {
        "fit_years": [int(fit["date"].dt.year.min()), args.fit_end_year],
        "weight_selection_years": [args.fit_end_year + 1, train_end],
        "selection_metric": "expected Recall@10; ties keep the smaller weight",
        "chosen_weights": dict(zip(chosen["weather_model"], chosen["weather_weight"])),
        "temporary_models_saved": False, "saved_models_changed": False,
        "validation_used_to_choose_weights": False, "test_evaluated": False,
        "noise_check": "paired bootstrap over prediction dates, 5000 resamples, seed 0",
        "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("\nValidation 2021-2022 (K=10 unless named):")
        print(summary.round(4).to_string(index=False))
        print("\nNet hits versus historical Top-10, with 95% interval over resampled dates:")
        print(noise.round(3).to_string(index=False))
        print("\nRepeated selections:")
        print(runs_detail.to_string(index=False))
        for key, parts in breakdowns.items():
            print(f"\nWhere the changes happen ({key}):")
            print(pd.concat(parts, ignore_index=True).round(2).to_string(index=False))
    print(f"\nFiles: {output}")


if __name__ == "__main__":
    main()

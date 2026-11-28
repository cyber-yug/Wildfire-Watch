"""Historical risk decides where, weather decides how many: choose beta, then check validation once.

1. Fit temporary models on 2006-2017 and choose each source's beta on
   2018-2020 (hits at 10 alerts per day on average). Validation is not used.
2. Apply the chosen beta to 2021-2022 with the saved models' scores and
   township rates from 2006-2020.
3. Compare with the fixed historical Top-10: hits gained and lost, a paired
   date-resampling noise check, how uneven the daily alert counts become,
   no-history townships and repeated selections.

The seasonal baseline is included as a calendar-only source, to see whether
weather adds anything beyond the time of year. Saved models are not changed
and the test years are never read.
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

from wildfirewatch.evaluation.alert_budget import (
    DEFAULT_BETAS, alerts_per_day, budget_curve, budget_scores, budget_selection, choose_beta, day_risk,
)
from wildfirewatch.evaluation.audit import KEYS, TARGET, historical_predictions, prepare_predictions
from wildfirewatch.evaluation.hybrid_ranking import (
    inner_selection_data, paired_day_bootstrap, run_summary, smoothed_township_rates,
)
from wildfirewatch.evaluation.priority_diagnostics import (
    HISTORY, history_group_results, selection_weights, swap_comparison, township_results,
)
from wildfirewatch.models.baseline import SeasonalPriorBaseline
from wildfirewatch.models.decision_tree import build_decision_tree
from wildfirewatch.models.input import load_approved_features, load_modeling_dataset
from wildfirewatch.models.logistic_regression import build_logistic_regression
from wildfirewatch.models.random_forest import build_random_forest
from wildfirewatch.utils.identifiers import pad_ats_trm
from wildfirewatch.utils.paths import model_config

SOURCES = ("baseline", "logistic_regression", "decision_tree", "random_forest")
BUILDERS = {
    "baseline": SeasonalPriorBaseline,
    "logistic_regression": build_logistic_regression,
    "decision_tree": build_decision_tree,
    "random_forest": build_random_forest,
}
LABELS = {
    "baseline": "Calendar only (seasonal baseline)", "logistic_regression": "Logistic regression",
    "decision_tree": "Decision tree", "random_forest": "Random forest",
}
COLORS = {"baseline": "#777777", "logistic_regression": "#BB7447", "decision_tree": "#3D768A", "random_forest": "#796DA4"}
PER_DAY = 10


def blend_name(source: str) -> str:
    return f"history x {source} day-risk"


def plot(inner_curve, validation_curve, chosen, selected, summary, output: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(11, 13), constrained_layout=True)
    betas = list(DEFAULT_BETAS)
    x = np.arange(len(betas))
    for source in SOURCES:
        for curve, style, period in ((inner_curve, "--", "2018–20 (choose)"), (validation_curve, "-", "2021–22 (check)")):
            part = curve.loc[curve["risk_source"].eq(source) & curve["alerts_per_day"].eq(PER_DAY)]
            part = part.set_index("beta").reindex(betas)
            axes[0].plot(x, part["recall"] * 100, style, color=COLORS[source], marker="o", markersize=3,
                         label=f"{LABELS[source]}, {period}")
    axes[0].set(xticks=x, xticklabels=[f"{b:g}" for b in betas], ylim=(30, 85),
                xlabel="beta (0 = same number of alerts every day = fixed historical list)",
                ylabel="Recall with 4,280 alerts (%)",
                title="1. Does letting the daily alert count follow the forecast help?")
    axes[0].legend(ncol=2, fontsize=8, loc="lower left", framealpha=0.95, edgecolor="none")

    best = summary.loc[summary["ranking"].str.startswith("history x")].sort_values("recall_10_per_day_budget").iloc[-1]
    daily = selected.loc[selected["model"].eq(best["ranking"])].groupby("date").agg(
        alerts=("weight", "sum"), fires=(TARGET, "sum"))
    # Prediction days side by side, so the winter gap doesn't take up half the chart.
    pos = np.arange(len(daily))
    axes[1].bar(pos, daily["alerts"], width=1.0, color="#9BB7C7", label="Alerts that day")
    axes[1].axhline(PER_DAY, color="#555555", linestyle="--", linewidth=1, label="Fixed list (10 every day)")
    fires = daily["fires"].to_numpy()
    axes[1].scatter(pos[fires > 0], fires[fires > 0], color="#B65753", s=12, zorder=3,
                    label="Townships with a report next day")
    month_starts = [i for i, d in enumerate(daily.index) if i == 0 or d.month != daily.index[i - 1].month]
    axes[1].set_xticks(month_starts, [daily.index[i].strftime("%b\n%Y") if daily.index[i].month == 4
                                      else daily.index[i].strftime("%b") for i in month_starts], fontsize=8)
    axes[1].set_xlim(-1, len(daily))
    source = best["ranking"].split(" ")[2]
    axes[1].set(ylabel="Townships",
                title=f"2. Alerts per day: history × {LABELS[source].lower()} day risk (fire seasons 2021–22)")
    axes[1].legend(loc="upper center", fontsize=8, ncol=3, framealpha=0.95, edgecolor="none")

    compared = summary.set_index("ranking").drop(index=HISTORY)
    compared = compared.loc[compared.index.str.startswith("history x")]
    y = np.arange(len(compared))
    gained = axes[2].barh(y, compared["gained_positives"], color="#47784E", label="Gained")
    lost = axes[2].barh(y, -compared["lost_positives"], color="#B65753", label="Lost")
    axes[2].bar_label(gained, fmt="%.1f", padding=4)
    axes[2].bar_label(lost, fmt="%.1f", padding=4)
    axes[2].axvline(0, color="#555555", linewidth=1)
    axes[2].set(yticks=y, yticklabels=[LABELS[r.split(" ")[2]] for r in compared.index], xlim=(-40, 40),
                xlabel="Positive township-days gained / lost versus the fixed historical Top-10 (2021–22)",
                title="3. What does moving alerts between days gain and lose?")
    axes[2].legend(loc="lower right", frameon=False)
    fig.suptitle("Historical risk decides where, the forecast decides how many", fontsize=15)
    fig.savefig(output / "alert_budget.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--fit-end-year", type=int, default=2017)
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = args.output_dir or root / "outputs/alert_budget"
    train_end = int(model_config()["split"]["train_end_year"])

    # Step 1: choose beta inside the training years only.
    dataset = load_modeling_dataset()
    features = load_approved_features()
    dataset["date"] = pd.to_datetime(dataset["date"])
    dataset["TRM"] = pad_ats_trm(dataset["TRM"])
    dataset = dataset.loc[dataset["date"].dt.year <= train_end]
    fit, select, inner_scores = inner_selection_data(
        dataset, features, BUILDERS,
        fit_end_year=args.fit_end_year, selection_end_year=train_end, train_end_year=train_end,
    )
    select = select.reset_index(drop=True)
    inner_rates = smoothed_township_rates(fit)
    inner_curve = pd.concat([
        budget_curve(select, inner_rates, day_risk(select, inner_scores[s]), risk_source=s) for s in SOURCES
    ], ignore_index=True)
    chosen = choose_beta(inner_curve, alerts_per_day=PER_DAY)
    print(f"beta chosen on {args.fit_end_year + 1}-{train_end}:")
    print(chosen.to_string(index=False))

    # Step 2: apply once to validation.
    source_file = root / "outputs/predictions/validation_predictions.csv"
    predictions = prepare_predictions(pd.read_csv(source_file, dtype={"TRM": "string"}, converters={"probability": float}))
    reference = predictions.loc[predictions["model"].eq("baseline")]
    train = reference.loc[reference["split"].eq("train")]
    val = reference.loc[reference["split"].eq("validation")].reset_index(drop=True)
    rates = smoothed_township_rates(train)
    n_days = val["date"].nunique()
    history = historical_predictions(train, val)
    parts = [selection_weights(history, k=PER_DAY)]
    curves = []
    for source in SOURCES:
        scored = predictions.loc[predictions["split"].eq("validation") & predictions["model"].eq(source)].reset_index(drop=True)
        risk = day_risk(scored, scored["probability"])
        beta = float(chosen.loc[chosen["risk_source"].eq(source), "beta"].iloc[0])
        parts.append(budget_selection(val, budget_scores(val, rates, risk, beta), PER_DAY * n_days, model=blend_name(source)))
        curves.append(budget_curve(val, rates, risk, risk_source=source))
    selected = pd.concat(parts, ignore_index=True)
    validation_curve = pd.concat(curves, ignore_index=True)

    # Step 3: compare with the fixed historical list.
    swaps, _ = swap_comparison(selected)
    noise = paired_day_bootstrap(selected)
    groups = history_group_results(selected, train)
    townships = township_results(selected, train)
    runs = run_summary(townships)
    spread = alerts_per_day(selected)
    other_budgets = validation_curve.merge(chosen[["risk_source", "beta"]], on=["risk_source", "beta"])
    other_budgets = other_budgets.pivot(index="risk_source", columns="alerts_per_day", values="recall")
    other_budgets.index = [blend_name(s) for s in other_budgets.index]
    hits = selected.groupby("model")["expected_hits"].sum()
    positives = int(val[TARGET].sum())
    summary = pd.DataFrame({"recall_10_per_day_budget": hits / positives})
    summary["recall_5_per_day_budget"] = other_budgets[5]
    summary["recall_20_per_day_budget"] = other_budgets[20]
    summary["beta"] = pd.Series({blend_name(r.risk_source): r.beta for r in chosen.itertuples()})
    summary = summary.join(swaps.set_index("model")[["gained_positives", "lost_positives", "net_positives"]])
    summary = summary.join(noise.set_index("model")[["ci_low", "ci_high", "share_below_zero"]].add_prefix("net_"))
    summary = summary.join(spread.set_index("model")).join(runs.set_index("model"))
    no_history = groups.loc[groups["history_group"].eq("no_training_reports")].set_index("model")
    summary["no_history_hits"] = no_history["expected_hits"]
    summary["no_history_positives"] = no_history["positives"]
    order = [HISTORY, *[blend_name(s) for s in SOURCES]]
    summary = summary.reindex(order).rename_axis("ranking").reset_index()
    # The fixed list's 5- and 20-per-day results are the beta = 0 points of the curve.
    flat = validation_curve.loc[validation_curve["beta"].eq(0) & validation_curve["risk_source"].eq("baseline")]
    summary.loc[summary["ranking"].eq(HISTORY), "recall_5_per_day_budget"] = flat.set_index("alerts_per_day").loc[5, "recall"]
    summary.loc[summary["ranking"].eq(HISTORY), "recall_20_per_day_budget"] = flat.set_index("alerts_per_day").loc[20, "recall"]

    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "chosen_beta": chosen, "selection_curve_2018_2020": inner_curve,
        "validation_curve_diagnostic": validation_curve, "summary": summary,
        "swaps": swaps, "noise_check": noise, "history_groups": groups,
        "townships": townships, "alerts_per_day": spread,
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    plot(inner_curve, validation_curve, chosen, selected, summary, output)
    inputs = [source_file, Path(__file__), ROOT / "src/wildfirewatch/evaluation/alert_budget.py"]
    manifest = {
        "fit_years": [int(fit["date"].dt.year.min()), args.fit_end_year],
        "beta_selection_years": [args.fit_end_year + 1, train_end],
        "selection_metric": f"expected hits at {PER_DAY} alerts per day on average; ties keep the smaller beta",
        "chosen_beta": dict(zip(chosen["risk_source"], chosen["beta"])),
        "total_alerts_validation": PER_DAY * n_days,
        "temporary_models_saved": False, "saved_models_changed": False,
        "validation_used_to_choose_beta": False, "test_evaluated": False,
        "noise_check": "paired bootstrap over prediction dates, 5000 resamples, seed 0",
        "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with pd.option_context("display.width", 220, "display.max_columns", 40):
        print(f"\nValidation 2021-2022 ({PER_DAY * n_days} alerts in total unless named):")
        print(summary.round(4).to_string(index=False))
    print(f"\nFiles: {output}")


if __name__ == "__main__":
    main()

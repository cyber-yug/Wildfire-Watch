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
    TARGET, daily_prioritization, historical_predictions, prepare_predictions,
)
from wildfirewatch.evaluation.priority_diagnostics import (
    HISTORY, compare_map_payload, history_group_results, selection_weights,
    swap_comparison, township_results, yearly_results,
)

LABELS = {
    "decision_tree": "Decision tree", "logistic_regression": "Logistic regression",
    "random_forest": "Random forest", HISTORY: "Historical township rate",
}


def plot_review(yearly, swaps, townships, output: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(output.resolve() / ".cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(LABELS)
    colors = ["#3D768A", "#BB7447", "#796DA4", "#47784E"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 12), constrained_layout=True)
    years = sorted(yearly["year"].unique())
    x = np.arange(len(years))
    for i, (name, color) in enumerate(zip(models, colors)):
        values = yearly.loc[yearly["model"].eq(name)].set_index("year").reindex(years)
        bars = axes[0].bar(x + (i - 1.5) * 0.18, values["recall"] * 100,
                           width=0.18, color=color, label=LABELS[name])
        axes[0].bar_label(bars, fmt="%.1f", fontsize=9, padding=3)
    axes[0].axhline(100 * 10 / 76, color="#555555", linestyle="--", linewidth=1,
                    label="Random expectation (13.16%)")
    axes[0].set(xticks=x, xticklabels=years, ylabel="Recall@10 (%)", ylim=(0, 100),
                title="1. Does the ranking hold up in both validation years?")
    axes[0].legend(ncol=2, loc="upper left", frameon=False, fontsize=9)

    compared = swaps.set_index("model").loc[models[:3]]
    y = np.arange(3)
    gained = axes[1].barh(y, compared["gained_positives"], color="#47784E", label="Gained")
    lost = axes[1].barh(y, -compared["lost_positives"], color="#B65753", label="Lost")
    axes[1].bar_label(gained, fmt="%.1f", padding=4)
    axes[1].bar_label(lost, fmt="%.1f", padding=4)
    axes[1].axvline(0, color="#555555", linewidth=1)
    axes[1].set(yticks=y, yticklabels=[LABELS[m] for m in models[:3]], xlim=(-110, 25),
                xlabel="Expected positive township-days gained / lost versus historical Top-10",
                title="2. What do changes from historical Top-10 gain and lose?")
    axes[1].legend(loc="lower right", frameon=False)

    runs = townships.groupby("model")[["certain_no_report_run", "possible_no_report_run"]].max().loc[models]
    y = np.arange(4)
    axes[2].hlines(y, runs.iloc[:, 0], runs.iloc[:, 1], color="#796DA4", linewidth=4)
    axes[2].scatter(runs.iloc[:, 0], y, color="#3D768A", s=55, label="Unavoidable with any tie choice")
    axes[2].scatter(runs.iloc[:, 1], y, color="#796DA4", s=25, label="Possible with some tie choices")
    for i, (lo, hi) in enumerate(runs.itertuples(index=False, name=None)):
        axes[2].text(hi + 4, i, str(lo) if lo == hi else f"{lo}–{hi}", va="center")
    axes[2].set(yticks=y, yticklabels=[LABELS[m] for m in models], xlim=(0, 200),
                xlabel="Longest consecutive selected days with no next-day report, at one township",
                title="3. How long do selections repeat without a next-day report?")
    axes[2].legend(loc="lower right", frameon=False, fontsize=9)
    fig.suptitle("What happens when we choose ten townships per day?", fontsize=16)
    fig.savefig(output / "priority_review.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Review existing daily rankings; no fitting or tuning.")
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--map-html", type=Path, help="Optional saved validation map to compare")
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = args.output_dir or root / "outputs/priority_review"
    source = root / "outputs/predictions/validation_predictions.csv"
    predictions = prepare_predictions(pd.read_csv(source, dtype={"TRM": "string"}, converters={"probability": float}))
    reference = predictions.loc[predictions["model"].eq("baseline")]
    train = reference.loc[reference["split"].eq("train")]
    val = reference.loc[reference["split"].eq("validation")]
    validation = predictions.loc[predictions["split"].eq("validation")]
    if not validation.groupby(["model", "date"]).size().eq(76).all():
        raise ValueError("This review expects the complete 76-township validation panel")
    history = historical_predictions(train, val)
    combined = pd.concat([validation, history], ignore_index=True)
    selected = selection_weights(combined, k=10)
    swaps, detail = swap_comparison(selected)
    yearly = yearly_results(selected)
    townships = township_results(selected, train)
    tables = {
        "swaps_top10": swaps, "yearly_top10": yearly, "townships_top10": townships,
        "training_history_groups_top10": history_group_results(selected, train),
    }
    # Keep every positive case, rather than selecting only dates that support a conclusion.
    cases = detail.loc[detail[TARGET].eq(1)].copy()
    cases["target_date"] = cases["date"] + pd.Timedelta(days=1)
    manifest = {"k": 10, "tie_decimals": 12, "refitted_models": False, "test_evaluated": False}
    inputs = [source]
    if args.map_html:
        map_summary, map_selections = compare_map_payload(args.map_html, validation)
        expected = daily_prioritization(validation, (10,)).set_index("model")["recall"]
        map_summary["current_expected_recall"] = map_summary["model"].map(expected)
        map_summary["payload_recall_difference"] = map_summary["payload_expected_recall"] - map_summary["current_expected_recall"]
        tables["map_comparison"] = map_summary
        if "map_threshold_selected" in map_selections:
            tables["map_threshold_differences"] = map_selections.loc[
                map_selections["map_threshold_selected"].ne(map_selections["current_threshold_selected"])
            ]
        cases = cases.merge(map_selections.drop(columns=TARGET), on=["model", "TRM", "date"], how="left", validate="one_to_one")
        inputs.append(args.map_html)
        print("Map comparison:")
        print(map_summary.to_string(index=False))
    tables["positive_cases_top10"] = cases
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    plot_review(yearly, swaps, townships, output)
    inputs.extend([Path(__file__), ROOT / "src/wildfirewatch/evaluation/priority_diagnostics.py",
                   ROOT / "src/wildfirewatch/evaluation/audit.py"])
    manifest["sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("\nSelection changes versus historical Top-10:")
    print(swaps.to_string(index=False))
    print("\nYearly results:")
    print(yearly.to_string(index=False))
    print(f"\nReview files: {output}")


if __name__ == "__main__":
    main()

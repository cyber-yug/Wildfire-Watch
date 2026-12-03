"""Recreate validation figures from the saved evaluation metric CSVs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from wildfirewatch.evaluation.audit import prepare_predictions
from wildfirewatch.visualization.model_plots import plot_ranking_curves, plot_validation_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-dir", type=Path, default=ROOT / "outputs" / "metrics")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "figures")
    parser.add_argument("--predictions", type=Path,
                        default=ROOT / "outputs" / "predictions" / "validation_predictions.csv")
    args = parser.parse_args()
    for name, path in plot_validation_summary(args.metrics_dir, args.output_dir).items():
        print(f"{name}: {path}")
    if args.predictions.exists():
        predictions = prepare_predictions(pd.read_csv(
            args.predictions, dtype={"TRM": "string"}, converters={"probability": float}))
        print(f"ranking_curves: {plot_ranking_curves(predictions, args.output_dir / 'validation_pr_roc_curves.png')}")


if __name__ == "__main__":
    main()

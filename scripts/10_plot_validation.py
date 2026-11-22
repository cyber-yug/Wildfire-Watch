"""Recreate validation figures from the saved evaluation metric CSVs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")

from wildfirewatch.visualization.model_plots import plot_validation_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-dir", type=Path, default=ROOT / "outputs" / "metrics")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "figures")
    args = parser.parse_args()
    for name, path in plot_validation_summary(args.metrics_dir, args.output_dir).items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfirewatch.evaluation.township_ranking import (
    SPLITS,
    TEST_SPLIT,
    VALIDATION_SPLIT,
    daily_recall_at_top_k,
    load_final_evaluation_predictions,
    prioritization_metrics,
    township_risk_summary,
)
from wildfirewatch.features.dataset_builder import load_approved_study_trms
from wildfirewatch.spatial.township import load_townships
from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import project_config, resolve_path
from wildfirewatch.visualization.risk_maps import (
    plot_risk_maps,
    write_daily_risk_map,
    write_risk_map,
)

logger = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Map township risk for the 76-township study area from the final-evaluation scores "
            "(B10, the historical list and the original models) and rank townships for regional "
            "prioritization. Nothing is scored here: the test split reads the committed, locked "
            "run in reports/final_test/run_1/."
        )
    )
    parser.add_argument(
        "--split",
        choices=SPLITS,
        default=VALIDATION_SPLIT,
        help=(
            "validation: the 2021–2022 dry run from scripts/16_final_evaluation.py; "
            "test: the locked 2023–2025 run (default: validation)."
        ),
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="Path to a script 16 predictions.parquet (default depends on --split).",
    )
    parser.add_argument(
        "--no-basemap",
        action="store_true",
        help="Draw the PNG without web map tiles (for offline runs).",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    split = args.split
    allow_test = split == TEST_SPLIT
    predictions = load_final_evaluation_predictions(args.predictions, split=split)
    study_trms = load_approved_study_trms()
    summary = township_risk_summary(predictions, split=split, allow_test=allow_test, study_trms=study_trms)
    metrics = prioritization_metrics(summary)
    daily_metrics = daily_recall_at_top_k(
        predictions, split=split, allow_test=allow_test, study_trms=study_trms
    )

    per_model = summary.groupby("model")["TRM"].nunique()
    short = per_model[per_model != len(study_trms)]
    if not short.empty:
        logger.warning(
            "Some models do not cover all %s study townships: %s", len(study_trms), short.to_dict()
        )

    outputs = resolve_path(project_config()["paths"]["outputs"])
    tables_dir = outputs / "tables"
    metrics_dir = outputs / "metrics"
    tables_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    ranking_path = tables_dir / f"township_risk_ranking_{split}.csv"
    metrics_path = metrics_dir / f"township_prioritization_{split}.csv"
    daily_metrics_path = metrics_dir / f"daily_prioritization_{split}.csv"
    summary.to_csv(ranking_path, index=False)
    metrics.to_csv(metrics_path, index=False)
    daily_metrics.to_csv(daily_metrics_path, index=False)

    townships = load_townships()
    townships = townships[townships["TRM"].isin(set(study_trms))]
    png = plot_risk_maps(townships, summary, split=split, basemap=not args.no_basemap)
    html = write_risk_map(townships, summary, split=split)
    daily_html = write_daily_risk_map(
        townships, predictions, split=split, allow_test=allow_test, study_trms=study_trms
    )

    for path in (ranking_path, metrics_path, daily_metrics_path, png, html, daily_html):
        logger.info("Wrote %s", path)
    logger.info("Regional prioritization, %s-period average:\n%s", split, metrics.to_string(index=False))
    logger.info("Regional prioritization, ranked within each day:\n%s", daily_metrics.to_string(index=False))


if __name__ == "__main__":
    main()

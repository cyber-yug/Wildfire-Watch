from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from wildfirewatch.features.dataset_builder import build_township_day_dataset
from wildfirewatch.features.dataset_reports import write_dataset_reports
from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import data_config, project_config, resolve_path

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the 76-township April–October next-day wildfire panel."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace data/processed/ml/township_day_dataset.parquet if it exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed = resolve_path(project_config()["paths"]["processed"])
    interim = resolve_path(project_config()["paths"]["interim"])
    outputs = resolve_path(project_config()["paths"]["outputs"]) / "tables"
    weather_path = processed / "weather" / "study_area_full_township_daily_weather.parquet"
    sidecar_path = processed / "weather" / "study_area_full_township_daily_weather.completeness.json"
    study_path = resolve_path(data_config()["study_area"]["township_list"])
    dest = processed / "ml" / "township_day_dataset.parquet"

    weather = pd.read_parquet(weather_path)
    fires = pd.read_csv(
        interim / "wildfires_with_township_assignment.csv",
        parse_dates=["event_date"],
        dtype={"TRM": "string"},
    )
    study = pd.read_csv(study_path, dtype={"TRM": "string"})
    panel = build_township_day_dataset(
        weather,
        fires,
        study,
        output_path=dest,
        overwrite=args.overwrite,
        weather_sidecar=sidecar_path,
        strict_features=True,
    )
    write_dataset_reports(
        panel,
        parquet_path=dest,
        validation_path=outputs / "township_day_dataset_validation.md",
        summary_path=outputs / "township_day_dataset_summary.md",
        distribution_path=outputs / "township_day_class_distribution.csv",
        completeness_path=outputs / "township_day_build_completeness.json",
        feature_list_path=processed / "ml" / "feature_columns.csv",
    )
    logger.info("Dataset written with %s rows", len(panel))


if __name__ == "__main__":
    main()

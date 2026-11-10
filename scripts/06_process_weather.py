from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import resolve_path
from wildfirewatch.weather.preprocessing import process_daymet_files

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate Daymet extracts and write a township-day Parquet panel. "
            "Missing observations are never filled."
        )
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=None,
        help=(
            "Download root (containing extracts/) or extract directory. "
            "If omitted, uses data/raw/weather/daymet/extracts."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Parquet destination. Default: data/processed/weather/township_daily_weather.parquet",
    )
    parser.add_argument(
        "--expected-townships",
        type=Path,
        default=None,
        help="CSV with approved TRM membership (final_study_area_townships.csv).",
    )
    parser.add_argument("--year-start", type=int, default=None)
    parser.add_argument("--year-end", type=int, default=None)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Write a diagnostic Parquet even if townships or years are missing. "
        "The completeness sidecar will still mark the dataset incomplete.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root = resolve_path(args.input_root) if args.input_root is not None else None
    output = resolve_path(args.output) if args.output is not None else None
    expected = resolve_path(args.expected_townships) if args.expected_townships is not None else None
    weather = process_daymet_files(
        input_root,
        write=True,
        dest=output,
        expected_townships=expected,
        year_start=args.year_start,
        year_end=args.year_end,
        allow_incomplete=args.allow_incomplete,
    )
    logger.info("Validated weather rows: %s townships=%s", len(weather), weather["TRM"].nunique())


if __name__ == "__main__":
    main()

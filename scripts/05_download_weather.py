from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from wildfirewatch.spatial.township import load_township_centroids
from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import data_config, resolve_path
from wildfirewatch.weather.downloader import download_study_area_weather

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download nearest 1 km Daymet grid-cell weather at township centroids. "
            "Does not finalize a study area. Refuses a full run without --input or --pilot."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="CSV with TRM, latitude, longitude. Required for a non-pilot download.",
    )
    parser.add_argument("--pilot", action="store_true", help="Technical test using centroid rows.")
    parser.add_argument("--limit", type=int, default=None, help="Download at most N townships.")
    parser.add_argument("--year-start", type=int, default=None)
    parser.add_argument("--year-end", type=int, default=None)
    parser.add_argument(
        "--years",
        type=str,
        default=None,
        help="Comma-separated years to fetch individually (e.g. 2006,2008,2025). "
        "Does not fill years between the first and last value.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Directory for raw_responses/, extracts/, and manifest.csv. "
        "Defaults to data/raw/weather/daymet.",
    )
    parser.add_argument("--force", action="store_true", help="Redownload even if manifest is success.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.pilot:
        townships = load_township_centroids()
        limit = args.limit if args.limit is not None else 3
        logger.warning(
            "Pilot download of %s centroid(s). This is not a study-area selection.",
            limit,
        )
    elif args.input is not None:
        townships = pd.read_csv(args.input, dtype={"TRM": "string"})
        limit = args.limit
    else:
        study = data_config()["study_area"]
        if study.get("finalized"):
            raise SystemExit(
                "Study area is finalized, but this script still requires an explicit "
                f"--input {study.get('township_list')} (or --pilot). "
                "It will not start a Daymet download on its own."
            )
        raise SystemExit(
            "Study area is not finalized. Pass --pilot for a tiny technical test "
            "or --input path/to/townships.csv once a region is approved."
        )

    years = None
    if args.years:
        years = [int(part.strip()) for part in args.years.split(",") if part.strip()]
    manifest = download_study_area_weather(
        townships,
        start_year=args.year_start,
        end_year=args.year_end,
        years=years,
        output_root=resolve_path(args.output_root) if args.output_root is not None else None,
        limit=limit,
        force=args.force,
    )
    logger.info("Manifest rows: %s", len(manifest))
    logger.info("Status counts:\n%s", manifest["status"].value_counts().to_string())


if __name__ == "__main__":
    main()

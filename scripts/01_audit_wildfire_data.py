from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfirewatch.data.cleaners import clean_wildfire_records
from wildfirewatch.data.loaders import load_wildfire_csv
from wildfirewatch.data.validators import validate_wildfire_frame
from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import project_config, resolve_path

logger = get_logger(__name__)


def main() -> None:
    raw = load_wildfire_csv()
    report = validate_wildfire_frame(raw)
    logger.info(
        "Rows=%s missing_required=%s issues=%s",
        report.n_rows,
        report.missing_required,
        report.issues,
    )
    if report.missing_required:
        raise SystemExit(f"Missing required columns: {report.missing_required}")
    cleaned = clean_wildfire_records(raw)
    dest = resolve_path(project_config()["paths"]["interim"])
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "wildfire_cleaned.csv"
    cleaned.to_csv(out, index=False)
    logger.info("Wrote %s (%s rows)", out, len(cleaned))


if __name__ == "__main__":
    main()

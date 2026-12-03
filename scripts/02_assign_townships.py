from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from wildfirewatch.spatial.spatial_join import assign_townships
from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import project_config, resolve_path

logger = get_logger(__name__)


def main() -> None:
    interim = resolve_path(project_config()["paths"]["interim"])
    fires = pd.read_csv(interim / "wildfire_cleaned.csv", parse_dates=["event_date"])
    assigned = assign_townships(fires)
    table = pd.DataFrame(assigned.drop(columns="geometry", errors="ignore"))
    dest = interim / "wildfires_with_township_assignment.csv"
    table.to_csv(dest, index=False)
    unmatched = table[table["TRM"].isna()]
    unmatched_path = interim / "unmatched_wildfires.csv"
    unmatched.to_csv(unmatched_path, index=False)
    logger.info(
        "Assigned townships for %s fires; unmatched=%s (written to %s)",
        len(table),
        len(unmatched),
        unmatched_path,
    )


if __name__ == "__main__":
    main()

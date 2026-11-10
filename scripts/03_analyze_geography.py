from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from wildfirewatch.spatial.study_area import township_summary
from wildfirewatch.spatial.township import load_townships
from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import project_config, resolve_path
from wildfirewatch.visualization.geographic_maps import plot_township_fire_counts
from wildfirewatch.visualization.wildfire_plots import plot_fires_by_year

logger = get_logger(__name__)


def main() -> None:
    interim = resolve_path(project_config()["paths"]["interim"])
    fires = pd.read_csv(interim / "wildfires_with_township_assignment.csv", parse_dates=["event_date"])
    summary = township_summary(fires)
    dest = interim / "township_wildfire_summary.csv"
    summary.to_csv(dest, index=False)
    plot_fires_by_year(fires)
    plot_township_fire_counts(load_townships(), summary)
    logger.info("Wrote geographic summary for %s townships", len(summary))


if __name__ == "__main__":
    main()

from __future__ import annotations

import pandas as pd

from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import data_config, project_config

logger = get_logger(__name__)


def _parse_dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=False)


def clean_wildfire_records(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize wildfire records.

    ``event_date`` is the calendar date of ``REPORTED_DATE`` only. Discovery and
    start timestamps are retained for audit and are never used as substitutes.
    """
    cfg = data_config()["wildfire"]
    cols = cfg["columns"]
    years = project_config()["years"]
    out = df.copy()

    out = out.rename(
        columns={
            cols["fire_id"]: "fire_number",
            cols["year"]: "fire_year",
            cols["latitude"]: "latitude",
            cols["longitude"]: "longitude",
            cols["reported_date"]: "reported_datetime",
        }
    )
    optional = {
        cols.get("discovered_date", "DISCOVERED_DATE"): "discovered_date",
        cols.get("start_date", "FIRE_START_DATE"): "start_date",
        cols.get("size", "CURRENT_SIZE"): "current_size",
        cols.get("size_class", "SIZE_CLASS"): "size_class",
        cols.get("cause", "GENERAL_CAUSE"): "cause",
        cols.get("fire_type", "FIRE_TYPE"): "fire_type",
    }
    for src, dst in optional.items():
        if src in out.columns and src != dst:
            out = out.rename(columns={src: dst})

    out["latitude"] = pd.to_numeric(out["latitude"], errors="coerce")
    out["longitude"] = pd.to_numeric(out["longitude"], errors="coerce")
    out["fire_year"] = pd.to_numeric(out["fire_year"], errors="coerce").astype("Int64")
    out["fire_number"] = out["fire_number"].astype("string")
    out["fire_id"] = out["fire_year"].astype(str) + "-" + out["fire_number"]

    out["reported_datetime"] = _parse_dates(out["reported_datetime"])
    out["event_date"] = out["reported_datetime"].dt.normalize()
    if "discovered_date" in out.columns:
        out["discovered_date"] = _parse_dates(out["discovered_date"])
    if "start_date" in out.columns:
        out["start_date"] = _parse_dates(out["start_date"])

    out["reported_date_missing"] = out["event_date"].isna()
    out["year_matches_reported"] = (
        out["event_date"].dt.year.astype("Int64") == out["fire_year"]
    )

    n_missing_reported = int(out["reported_date_missing"].sum())
    n_year_mismatch = int((~out["year_matches_reported"] & ~out["reported_date_missing"]).sum())
    if n_missing_reported:
        logger.warning("%s records have missing/invalid REPORTED_DATE", n_missing_reported)
    if n_year_mismatch:
        logger.warning("%s records have YEAR != REPORTED_DATE year", n_year_mismatch)

    bounds = cfg["alberta_bounds"]
    out = out.dropna(subset=["latitude", "longitude", "fire_id"])
    out = out[
        out["latitude"].between(bounds["min_lat"], bounds["max_lat"])
        & out["longitude"].between(bounds["min_lon"], bounds["max_lon"])
    ]
    out = out[out["fire_year"].between(years["start"], years["end"])]
    out = out.drop_duplicates(subset=["fire_id"])
    return out.reset_index(drop=True)

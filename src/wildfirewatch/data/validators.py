from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from wildfirewatch.utils.paths import data_config


@dataclass
class ValidationReport:
    n_rows: int
    missing_required: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.missing_required


def validate_wildfire_frame(df: pd.DataFrame) -> ValidationReport:
    """Validate the raw Alberta wildfire extract.

    ``issues`` are informational (bounding box, missing coordinates, dates).
    Missing required columns are the only hard failure.
    """
    cfg = data_config()["wildfire"]
    required = list(cfg["required_columns"])
    missing = [col for col in required if col not in df.columns]
    issues: list[str] = []
    if df.empty:
        issues.append("Wildfire table is empty.")

    cols = cfg["columns"]
    lat_col, lon_col = cols["latitude"], cols["longitude"]
    if lat_col in df.columns and lon_col in df.columns:
        lat = pd.to_numeric(df[lat_col], errors="coerce")
        lon = pd.to_numeric(df[lon_col], errors="coerce")
        bounds = cfg["alberta_bounds"]
        in_bounds = lat.between(bounds["min_lat"], bounds["max_lat"]) & lon.between(
            bounds["min_lon"], bounds["max_lon"]
        )
        n_bad = int((~in_bounds & lat.notna() & lon.notna()).sum())
        if n_bad:
            issues.append(f"{n_bad} records fall outside Alberta bounding box.")
        n_missing_xy = int(lat.isna().sum() + lon.isna().sum())
        if n_missing_xy:
            issues.append(f"{n_missing_xy} missing coordinate values.")

    reported_col = cols.get("reported_date", "REPORTED_DATE")
    if reported_col in df.columns:
        reported = pd.to_datetime(df[reported_col], errors="coerce")
        n_bad_dates = int(reported.isna().sum())
        if n_bad_dates:
            issues.append(f"{n_bad_dates} missing or unparseable REPORTED_DATE values.")
        year_col = cols["year"]
        if year_col in df.columns:
            years = pd.to_numeric(df[year_col], errors="coerce")
            mismatch = int(((reported.dt.year != years) & reported.notna() & years.notna()).sum())
            if mismatch:
                issues.append(
                    f"{mismatch} records have {year_col} different from REPORTED_DATE year."
                )

    return ValidationReport(n_rows=len(df), missing_required=missing, issues=issues)

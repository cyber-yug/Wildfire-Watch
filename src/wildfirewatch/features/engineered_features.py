"""Engineered features for the model-improvement experiments.

Every feature for prediction date ``t`` uses only information available at the
end of day ``t``:

* weather observations dated ``t`` or earlier (the same cutoff as the existing
  lag/rolling features), and
* wildfire reports whose ``REPORTED_DATE`` is ``t`` or earlier.

The target on row ``t`` is a report on ``t+1``, so no feature window may reach
``t+1``. ``tests/test_engineered_features.py`` checks this by changing future
reports and weather and confirming that earlier features do not move.

Feature groups
--------------
``dryness``    Weather-derived dryness indicators (Daymet only).
``history``    The township's own past report activity.
``neighbour``  Recent reports near the township and across the region.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from wildfirewatch.utils.identifiers import pad_ats_trm

DRY_DAY_MM = 1.0
DAYS_SINCE_CAP = 1000
SNOW_FREE_CAP = 400
PRIOR_RATE_PSEUDO_DAYS = 500
NEIGHBOUR_RADIUS_KM = 25.0
REGIONAL_RADIUS_KM = 75.0
SEASON_MONTHS = (4, 10)
SEASON_DAYS = 214

DRYNESS_FEATURES = [
    "vpd_kpa",
    "vpd_roll3",
    "vpd_roll7",
    "dry_run_days",
    "prcp_sum30",
    "prcp_sum60",
    "snow_free_days",
    "tmax_anom30",
]
HISTORY_FEATURES = [
    "hist_log_rate_prior_years",
    "hist_log_prev_season",
    "hist_log_reports_365d",
    "hist_log_reports_30d",
    "hist_log_reports_7d",
    "hist_log_days_since_report",
]
NEIGHBOUR_FEATURES = [
    "nbr_log_fires_7d",
    "nbr_log_fires_30d",
    "reg_log_fires_1d",
    "reg_log_fires_7d",
]
FEATURE_GROUPS = {
    "dryness": DRYNESS_FEATURES,
    "history": HISTORY_FEATURES,
    "neighbour": NEIGHBOUR_FEATURES,
}


def _run_length(flag: pd.Series) -> pd.Series:
    """Length of the current run of True values ending at each row."""
    flag = flag.astype(bool)
    blocks = (~flag).cumsum()
    return flag.groupby(blocks).cumsum().astype(float)


def _full_calendar(frame: pd.DataFrame) -> None:
    """Require consecutive days, allowing Daymet's 365-day leap-year convention.

    Daymet drops December 31 in leap years, so Dec 30 -> Jan 1 is the only
    permitted gap. It falls outside the fire season; trailing windows count
    rows, so a window that spans it is one calendar day longer.
    """
    diffs = frame.groupby("TRM")["date"].diff()
    ok = diffs.isna() | diffs.eq(pd.Timedelta(days=1))
    leap_gap = (
        diffs.eq(pd.Timedelta(days=2))
        & frame["date"].dt.month.eq(1)
        & frame["date"].dt.day.eq(1)
        & (frame["date"] - pd.Timedelta(days=1)).dt.is_leap_year
    )
    if not (ok | leap_gap).all():
        raise ValueError("Daily series must be complete and consecutive per township")


def dryness_features(weather: pd.DataFrame) -> pd.DataFrame:
    """Dryness indicators from the full daily Daymet panel (all calendar days).

    * ``vpd_kpa``: vapour-pressure deficit at tmax, ``es(tmax) - vp`` in kPa,
      with the Tetens saturation formula. Daymet ``vp`` is daily mean vapour
      pressure in Pa, so this is an approximation of afternoon dryness.
    * ``vpd_roll3`` / ``vpd_roll7``: trailing means ending on ``t``.
    * ``dry_run_days``: consecutive days ending on ``t`` with prcp < 1 mm.
    * ``prcp_sum30`` / ``prcp_sum60``: trailing precipitation totals (mm).
    * ``snow_free_days``: consecutive days ending on ``t`` with swe == 0, capped.
    * ``tmax_anom30``: 3-day mean tmax minus 30-day mean tmax (warming trend).
    """
    frame = weather[["TRM", "date", "tmax", "prcp", "vp", "swe"]].copy()
    frame["TRM"] = pad_ats_trm(frame["TRM"])
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame = frame.sort_values(["TRM", "date"]).reset_index(drop=True)
    _full_calendar(frame)

    es = 0.6108 * np.exp(17.27 * frame["tmax"] / (frame["tmax"] + 237.3))
    frame["vpd_kpa"] = (es - frame["vp"] / 1000.0).clip(lower=0.0)
    grouped = frame.groupby("TRM", sort=False)
    frame["vpd_roll3"] = grouped["vpd_kpa"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    frame["vpd_roll7"] = grouped["vpd_kpa"].transform(lambda s: s.rolling(7, min_periods=1).mean())
    frame["dry_run_days"] = grouped["prcp"].transform(lambda s: _run_length(s < DRY_DAY_MM))
    frame["prcp_sum30"] = grouped["prcp"].transform(lambda s: s.rolling(30, min_periods=1).sum())
    frame["prcp_sum60"] = grouped["prcp"].transform(lambda s: s.rolling(60, min_periods=1).sum())
    frame["snow_free_days"] = grouped["swe"].transform(
        lambda s: _run_length(s <= 0).clip(upper=SNOW_FREE_CAP)
    )
    tmax3 = grouped["tmax"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    tmax30 = grouped["tmax"].transform(lambda s: s.rolling(30, min_periods=1).mean())
    frame["tmax_anom30"] = tmax3 - tmax30
    return frame[["TRM", "date", *DRYNESS_FEATURES]]


def _haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def _prepare_fires(fires: pd.DataFrame) -> pd.DataFrame:
    out = fires[["TRM", "reported_datetime", "latitude", "longitude"]].copy()
    out["TRM"] = pad_ats_trm(out["TRM"])
    out["report_date"] = pd.to_datetime(out["reported_datetime"], errors="coerce").dt.normalize()
    return out.dropna(subset=["report_date", "latitude", "longitude"])


def history_features(
    calendar: pd.DataFrame,
    fires: pd.DataFrame,
    *,
    pseudo_days: int = PRIOR_RATE_PSEUDO_DAYS,
) -> pd.DataFrame:
    """The township's own report history, from reports dated on or before ``t``.

    ``calendar`` holds every (TRM, date) on the full daily calendar. A
    "report-day" is a date with at least one report in the township, which is
    the same unit as the target.

    * ``hist_log_rate_prior_years``: log of the shrunk report-day rate over
      fire seasons (April–October) of *earlier calendar years only*,
      ``(n + m * p0) / (N + m)``, where ``p0`` is the pooled rate of all study
      townships over the same earlier years and ``m`` is ``pseudo_days``.
      Missing in the first year of data.
    * ``hist_log_prev_season``: log1p report-days in the previous year's season.
    * ``hist_log_reports_{365,30,7}d``: log1p report-days in the trailing window
      ending on ``t`` (includes ``t``; reports on ``t`` are known at end of day).
    * ``hist_log_days_since_report``: log1p days since the latest report-day on
      or before ``t``, capped at ``DAYS_SINCE_CAP``.
    """
    cal = calendar[["TRM", "date"]].copy()
    cal["TRM"] = pad_ats_trm(cal["TRM"])
    cal["date"] = pd.to_datetime(cal["date"]).dt.normalize()
    cal = cal.sort_values(["TRM", "date"]).reset_index(drop=True)
    _full_calendar(cal)

    events = _prepare_fires(fires)
    events = events[events["TRM"].isin(set(cal["TRM"]))][["TRM", "report_date"]].drop_duplicates()
    events = events.rename(columns={"report_date": "date"}).assign(report_day=1.0)
    cal = cal.merge(events, on=["TRM", "date"], how="left")
    cal["report_day"] = cal["report_day"].fillna(0.0)

    grouped = cal.groupby("TRM", sort=False)["report_day"]
    for window in (365, 30, 7):
        cal[f"hist_log_reports_{window}d"] = np.log1p(
            grouped.transform(lambda s, w=window: s.rolling(w, min_periods=1).sum())
        )
    last_report = cal["date"].where(cal["report_day"] > 0).groupby(cal["TRM"]).ffill()
    since = (cal["date"] - last_report).dt.days.fillna(DAYS_SINCE_CAP).clip(upper=DAYS_SINCE_CAP)
    cal["hist_log_days_since_report"] = np.log1p(since)

    cal["year"] = cal["date"].dt.year
    in_season = cal["date"].dt.month.between(*SEASON_MONTHS)
    season = cal[in_season].groupby(["TRM", "year"])["report_day"].sum().unstack("year").sort_index(axis=1)
    years = season.columns.to_numpy()
    prior_counts = season.cumsum(axis=1).shift(1, axis=1).fillna(0.0)
    n_prior_years = np.arange(len(years))
    prior_days = pd.Series(n_prior_years * SEASON_DAYS, index=years)
    pooled = prior_counts.sum(axis=0) / (prior_days * len(season))
    rate = (prior_counts + pseudo_days * pooled) / (prior_days + pseudo_days)
    rate.loc[:, prior_days.index[prior_days.eq(0)]] = np.nan
    prev = season.shift(1, axis=1)
    for table in (rate, prev):
        table.index.name, table.columns.name = "TRM", "year"
    yearly = pd.DataFrame({
        "hist_log_rate_prior_years": np.log(rate.stack()),
        "hist_log_prev_season": np.log1p(prev.stack()),
    }).reset_index()
    cal = cal.merge(yearly, on=["TRM", "year"], how="left")
    return cal[["TRM", "date", *HISTORY_FEATURES]]


def neighbour_features(
    calendar: pd.DataFrame,
    fires: pd.DataFrame,
    centroids: pd.DataFrame,
    *,
    neighbour_km: float = NEIGHBOUR_RADIUS_KM,
    regional_km: float = REGIONAL_RADIUS_KM,
) -> pd.DataFrame:
    """Recent reports near each township, from all Alberta records dated <= ``t``.

    * ``nbr_log_fires_{7,30}d``: log1p fires within ``neighbour_km`` of the
      township centroid but *outside* the township itself.
    * ``reg_log_fires_{1,7}d``: log1p fires within ``regional_km`` (including
      the township), on day ``t`` and over the trailing 7 days.
    """
    cal = calendar[["TRM", "date"]].copy()
    cal["TRM"] = pad_ats_trm(cal["TRM"])
    cal["date"] = pd.to_datetime(cal["date"]).dt.normalize()
    cal = cal.sort_values(["TRM", "date"]).reset_index(drop=True)
    _full_calendar(cal)

    cents = centroids[["TRM", "latitude", "longitude"]].copy()
    cents["TRM"] = pad_ats_trm(cents["TRM"])
    cents = cents[cents["TRM"].isin(set(cal["TRM"]))]
    if set(cents["TRM"]) != set(cal["TRM"]):
        raise ValueError("Every township needs a centroid")
    events = _prepare_fires(fires)
    # Fires without a township assignment still count as nearby activity.
    event_trm = events["TRM"].astype("string").fillna("").to_numpy(dtype=object)

    pieces = []
    for row in cents.itertuples(index=False):
        dist = _haversine_km(row.latitude, row.longitude, events["latitude"].to_numpy(), events["longitude"].to_numpy())
        near = events.loc[(dist <= neighbour_km) & (event_trm != row.TRM)]
        region = events.loc[dist <= regional_km]
        pieces.append(pd.concat([
            near.groupby("report_date").size().rename("nbr").to_frame(),
            region.groupby("report_date").size().rename("reg").to_frame(),
        ], axis=1, sort=True).assign(TRM=row.TRM))
    counts = pd.concat(pieces).rename_axis("date").reset_index()
    cal = cal.merge(counts, on=["TRM", "date"], how="left")
    cal[["nbr", "reg"]] = cal[["nbr", "reg"]].fillna(0.0)
    grouped = cal.groupby("TRM", sort=False)
    cal["nbr_log_fires_7d"] = np.log1p(grouped["nbr"].transform(lambda s: s.rolling(7, min_periods=1).sum()))
    cal["nbr_log_fires_30d"] = np.log1p(grouped["nbr"].transform(lambda s: s.rolling(30, min_periods=1).sum()))
    cal["reg_log_fires_1d"] = np.log1p(cal["reg"])
    cal["reg_log_fires_7d"] = np.log1p(grouped["reg"].transform(lambda s: s.rolling(7, min_periods=1).sum()))
    return cal[["TRM", "date", *NEIGHBOUR_FEATURES]]


def add_engineered_features(
    panel: pd.DataFrame,
    weather: pd.DataFrame,
    fires: pd.DataFrame,
    centroids: pd.DataFrame,
) -> pd.DataFrame:
    """Attach all engineered groups to the township-day panel by (TRM, date)."""
    calendar = weather[["TRM", "date"]].copy()
    calendar["TRM"] = pad_ats_trm(calendar["TRM"])
    calendar["date"] = pd.to_datetime(calendar["date"]).dt.normalize()
    out = panel.copy()
    out["TRM"] = pad_ats_trm(out["TRM"])
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    for part in (
        dryness_features(weather),
        history_features(calendar, fires),
        neighbour_features(calendar, fires, centroids),
    ):
        out = out.merge(part, on=["TRM", "date"], how="left", validate="one_to_one")
    return out

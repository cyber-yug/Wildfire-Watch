from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from wildfirewatch.evaluation.validation import temporal_split
from wildfirewatch.features.temporal import add_temporal_features
from wildfirewatch.features.weather_features import (
    DEFAULT_VALUE_COLS,
    LAG_DAYS,
    ROLL_WINDOWS,
    add_weather_lags,
)
from wildfirewatch.spatial.study_area import fire_season_day_count
from wildfirewatch.utils.identifiers import pad_ats_trm, valid_trm_mask
from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import data_config, model_config, project_config, resolve_path

logger = get_logger(__name__)

WEATHER_PREFIXES = ("tmax", "tmin", "tavg", "prcp", "srad", "vp", "swe", "dayl")
TEMPORAL_FEATURES = ("sin_doy", "cos_doy", "month", "doy")
NON_FEATURE_COLUMNS = {
    "TRM",
    "date",
    "year",
    "week",
    "split",
    "report_date",
    "n_reports_next_day",
    "reported_next_day",
}
INCIDENT_WEATHER_FIELDS = {
    "TEMPERATURE",
    "RELATIVE_HUMIDITY",
    "WIND_DIRECTION",
    "WIND_SPEED",
    "WEATHER_CONDITIONS_OVER_FIRE",
    "temperature",
    "relative_humidity",
    "wind_speed",
}
REQUIRED_WEATHER_COLUMNS = ["tmin", "tmax", "tavg", "prcp", "vp", "srad", "swe"]
REQUIRED_LAG_FEATURES = [
    f"{col}_lag{lag}" for col in DEFAULT_VALUE_COLS for lag in LAG_DAYS
] + [
    f"{col}_roll{window}" for col in DEFAULT_VALUE_COLS for window in (3, 7)
]


def _fire_season_mask(dates: pd.Series) -> pd.Series:
    season = project_config()["fire_season"]
    months = dates.dt.month
    return months.between(season["start_month"], season["end_month"])


def _target_name() -> str:
    return str(model_config().get("target", "reported_next_day"))


def _atomic_to_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def load_approved_study_trms(path: Path | str | None = None) -> pd.Series:
    cfg = data_config()["study_area"]
    source = Path(path) if path is not None else resolve_path(cfg["township_list"])
    frame = pd.read_csv(source, dtype={"TRM": "string"})
    if "TRM" not in frame.columns:
        raise ValueError(f"{source} has no TRM column.")
    trms = pad_ats_trm(frame["TRM"]).dropna()
    if trms.duplicated().any():
        raise ValueError("Study-area township list has duplicate TRMs.")
    return trms.astype("string")


def assert_weather_sidecar_complete(sidecar_path: Path | str) -> dict:
    """Require the audited weather completeness JSON to report complete=true."""
    path = Path(sidecar_path)
    if not path.exists():
        raise FileNotFoundError(f"Weather completeness sidecar not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("complete") is not True:
        raise ValueError(
            "Weather dataset is not marked complete; refusing to build the ML panel. "
            f"sidecar={path} complete={payload.get('complete')!r} issues={payload.get('issues')}"
        )
    return payload


def next_day_report_labels(fires: pd.DataFrame) -> pd.DataFrame:
    """Collapse fires to township-day positives, then shift to prediction date t.

    A fire reported on day t+1 becomes ``reported_next_day=1`` on date t.
    """
    frame = fires.copy()
    frame["TRM"] = pad_ats_trm(frame["TRM"])
    frame = frame[valid_trm_mask(frame["TRM"])]
    frame["event_date"] = pd.to_datetime(frame["event_date"], errors="coerce").dt.normalize()
    frame = frame[frame["event_date"].notna()]
    labels = (
        frame.groupby(["TRM", "event_date"], as_index=False)
        .size()
        .rename(columns={"event_date": "report_date", "size": "n_reports_next_day"})
    )
    labels["date"] = labels["report_date"] - pd.Timedelta(days=1)
    labels[_target_name()] = 1
    return labels[["TRM", "date", "report_date", "n_reports_next_day", _target_name()]]


def _assign_split(panel: pd.DataFrame) -> pd.DataFrame:
    splits = temporal_split(panel[["date"]].assign(reported_next_day=0))
    out = panel.copy()
    out["split"] = pd.Series(pd.NA, index=out.index, dtype="string")
    for name, part in splits.items():
        out.loc[part.index, "split"] = name
    if out["split"].isna().any():
        raise ValueError("Some panel rows were not assigned a temporal split.")
    return out


def build_township_day_dataset(
    weather: pd.DataFrame,
    fires: pd.DataFrame,
    study_townships: pd.DataFrame,
    output_path: Path | None = None,
    *,
    overwrite: bool = False,
    weather_sidecar: Path | str | None = None,
    strict_features: bool = False,
) -> pd.DataFrame:
    """Build a township-day panel for next-day reported-fire prediction.

    Row date ``t`` is the prediction date. Lags and rolling windows are computed
    on the full daily weather series, then the panel is restricted to fire
    season. Features use weather available on ``t``. The target is 1 if at
    least one wildfire is reported on ``t+1``.
    """
    if weather_sidecar is not None:
        assert_weather_sidecar_complete(weather_sidecar)

    target = _target_name()
    study_ids = pad_ats_trm(study_townships["TRM"]).dropna()
    if study_ids.duplicated().any():
        raise ValueError("Study township table has duplicate TRMs.")
    study_set = set(study_ids.astype(str))
    if not study_set:
        raise ValueError("Study township table is empty.")

    weather = weather.copy()
    weather["TRM"] = pad_ats_trm(weather["TRM"])
    weather["date"] = pd.to_datetime(weather["date"], errors="coerce").dt.normalize()
    missing_weather_cols = [col for col in REQUIRED_WEATHER_COLUMNS if col not in weather.columns]
    if missing_weather_cols:
        raise ValueError(f"Weather table missing required columns: {missing_weather_cols}")
    n_dup = int(weather.duplicated(["TRM", "date"]).sum())
    if n_dup:
        raise ValueError(f"Weather table has {n_dup} duplicate (TRM, date) keys.")
    extra_weather = sorted(set(weather["TRM"].dropna().astype(str)) - study_set)
    weather = weather[weather["TRM"].isin(study_set) & weather["date"].notna()]
    found = set(weather["TRM"].astype(str))
    missing = sorted(study_set - found)
    if missing:
        raise ValueError(f"Weather is missing approved townships: {missing}")
    if extra_weather:
        logger.warning("Ignoring %s weather TRMs outside the study area", len(extra_weather))

    # Lags/rolls on the full calendar, then keep April–October prediction dates.
    weather = add_weather_lags(weather)
    weather = add_temporal_features(weather)
    weather = weather[_fire_season_mask(weather["date"])].copy()

    fires = fires.copy()
    fires["TRM"] = pad_ats_trm(fires["TRM"])
    n_invalid_trm = int((~valid_trm_mask(fires["TRM"])).sum())
    if n_invalid_trm:
        logger.warning("Excluding %s fires with missing/invalid TRM from labels", n_invalid_trm)
    unexpected_fire_trms = sorted(set(fires.loc[valid_trm_mask(fires["TRM"]), "TRM"].astype(str)) - study_set)
    if unexpected_fire_trms:
        logger.info(
            "Ignoring %s fire records whose TRMs are outside the study area",
            int(fires["TRM"].isin(unexpected_fire_trms).sum()),
        )
    fires = fires[fires["TRM"].isin(study_set)]
    labels = next_day_report_labels(fires)

    panel = weather.merge(labels, on=["TRM", "date"], how="left")
    panel["n_reports_next_day"] = panel["n_reports_next_day"].fillna(0).astype(int)
    panel[target] = panel[target].fillna(0).astype(int)

    blocked = [col for col in panel.columns if col in INCIDENT_WEATHER_FIELDS]
    if blocked:
        panel = panel.drop(columns=blocked)
        logger.warning("Dropped incident-time weather fields: %s", blocked)

    if panel.duplicated(["TRM", "date"]).any():
        raise ValueError("Panel has duplicate (TRM, date) keys after the label join.")
    unexpected_panel = sorted(set(panel["TRM"].astype(str)) - study_set)
    if unexpected_panel:
        raise ValueError(f"Panel contains unexpected TRMs: {unexpected_panel}")
    if set(panel["TRM"].astype(str)) != study_set:
        raise ValueError("Panel township membership does not match the approved study area.")

    if strict_features:
        present_lags = [col for col in REQUIRED_LAG_FEATURES if col in panel.columns]
        missing_lag_cols = [col for col in REQUIRED_LAG_FEATURES if col not in panel.columns]
        if missing_lag_cols:
            raise ValueError(f"Panel is missing required lag/roll columns: {missing_lag_cols}")
        null_lags = {
            col: int(panel[col].isna().sum()) for col in present_lags if panel[col].isna().any()
        }
        if null_lags:
            raise ValueError(
                "Required lag/roll features have missing values on prediction dates "
                f"(not filled): {null_lags}"
            )

    panel = _assign_split(panel)
    panel = panel.sort_values(["TRM", "date"]).reset_index(drop=True)

    if output_path is not None:
        output_path = Path(output_path)
        if output_path.exists() and not overwrite:
            raise FileExistsError(
                f"{output_path} already exists. Pass overwrite=True or --overwrite "
                "to replace it."
            )
        _atomic_to_parquet(panel, output_path)
        logger.info("Wrote township-day dataset to %s", output_path)
    logger.info(
        "Township-day dataset: %s rows, positive rate=%.4f",
        len(panel),
        panel[target].mean() if len(panel) else float("nan"),
    )
    return panel


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols: list[str] = []
    target = _target_name()
    for col in df.columns:
        if col in INCIDENT_WEATHER_FIELDS or col in NON_FEATURE_COLUMNS or col == target:
            continue
        if col in TEMPORAL_FEATURES:
            cols.append(col)
            continue
        if any(col == prefix or col.startswith(f"{prefix}_") for prefix in WEATHER_PREFIXES):
            cols.append(col)
    return cols


def expected_fire_season_rows(n_townships: int, start_year: int, end_year: int) -> int:
    return n_townships * fire_season_day_count(start_year, end_year)

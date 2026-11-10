from __future__ import annotations

import pandas as pd

from wildfirewatch.utils.identifiers import pad_ats_trm, valid_trm_mask

LAG_DAYS = (1, 3, 7)
ROLL_WINDOWS = (3, 7, 14)
DEFAULT_VALUE_COLS = ["tmax", "tmin", "tavg", "prcp", "srad", "vp", "swe"]


def add_weather_lags(
    weather: pd.DataFrame,
    group_col: str = "TRM",
    date_col: str = "date",
    value_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Lag and rolling weather features available at the end of date t.

    Rolling windows include the current day (prediction cutoff) and exclude
    future days. ``*_lagk`` is the observation from t-k.
    """
    value_cols = value_cols or DEFAULT_VALUE_COLS
    out = weather.copy()
    out[group_col] = pad_ats_trm(out[group_col])
    out = out[valid_trm_mask(out[group_col])]
    out[date_col] = pd.to_datetime(out[date_col])
    out = out.sort_values([group_col, date_col])
    out = out.drop_duplicates([group_col, date_col], keep="first")
    grouped = out.groupby(group_col, sort=False)
    for col in value_cols:
        if col not in out.columns:
            continue
        for lag in LAG_DAYS:
            out[f"{col}_lag{lag}"] = grouped[col].shift(lag)
        for window in ROLL_WINDOWS:
            out[f"{col}_roll{window}"] = grouped[col].transform(
                lambda s, w=window: s.rolling(w, min_periods=max(1, w // 2)).mean()
            )
        out[f"{col}_roll7_sum"] = grouped[col].transform(
            lambda s: s.rolling(7, min_periods=3).sum()
        )
    return out.reset_index(drop=True)

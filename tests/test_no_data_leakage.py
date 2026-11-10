import pandas as pd
import pytest

from wildfirewatch.evaluation.validation import assert_no_future_dates, temporal_split
from wildfirewatch.features.weather_features import add_weather_lags


def test_temporal_split_has_no_overlap():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2018-06-01",
                    "2020-06-01",
                    "2021-06-01",
                    "2023-06-01",
                    "2025-06-01",
                    "2026-06-01",
                ]
            ),
            "reported_next_day": [0, 1, 0, 1, 1, 0],
        }
    )
    splits = temporal_split(df)
    assert splits["test"]["date"].dt.year.max() == 2025
    assert 2026 not in set(splits["test"]["date"].dt.year)
    assert_no_future_dates(splits["train"], splits["validation"])
    assert_no_future_dates(splits["validation"], splits["test"])
    with pytest.raises(ValueError):
        assert_no_future_dates(splits["test"], splits["train"])


def test_rolling_features_do_not_use_future_observations():
    weather = pd.DataFrame(
        {
            "TRM": ["A", "A", "A"],
            "date": pd.to_datetime(["2020-06-01", "2020-06-02", "2020-06-03"]),
            "tmax": [100.0, 0.0, 999.0],
            "tmin": [0.0, 0.0, 0.0],
            "tavg": [50.0, 0.0, 0.0],
            "prcp": [0.0, 0.0, 0.0],
            "srad": [0.0, 0.0, 0.0],
            "vp": [0.0, 0.0, 0.0],
        }
    )
    out = add_weather_lags(weather)
    # Day t=2020-06-02 may use 100 and 0, but must not use the future 999.
    assert out.loc[1, "tmax_roll3"] == 50.0
    assert 999.0 not in {out.loc[0, "tmax_roll3"], out.loc[1, "tmax_roll3"]}

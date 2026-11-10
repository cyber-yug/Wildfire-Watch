import pandas as pd

from wildfirewatch.features.temporal import add_temporal_features
from wildfirewatch.features.weather_features import add_weather_lags


def test_temporal_features_cyclic():
    df = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-07-01"])})
    out = add_temporal_features(df)
    assert "sin_doy" in out.columns
    assert out.loc[0, "month"] == 1


def test_weather_lags_do_not_use_future_days():
    weather = pd.DataFrame(
        {
            "TRM": ["A"] * 5,
            "date": pd.date_range("2020-06-01", periods=5),
            "tmax": [10, 20, 30, 40, 50],
            "tmin": [0, 1, 2, 3, 4],
            "tavg": [5, 10, 15, 20, 25],
            "prcp": [1, 0, 0, 2, 0],
            "srad": [1, 1, 1, 1, 1],
            "vp": [1, 1, 1, 1, 1],
        }
    )
    out = add_weather_lags(weather)
    assert pd.isna(out.loc[0, "tmax_lag1"])
    assert out.loc[1, "tmax_lag1"] == 10
    # Rolling at day 3 (index 2) uses days 1-3, never day 4 or 5.
    assert out.loc[2, "tmax_roll3"] == 20
    assert out.loc[0, "tmax_roll3"] == 10

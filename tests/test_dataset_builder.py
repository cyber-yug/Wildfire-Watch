import pandas as pd
import pytest

from wildfirewatch.features.dataset_builder import (
    build_township_day_dataset,
    feature_columns,
    next_day_report_labels,
)


def _weather() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "TRM": ["100"] * 3,
            "date": pd.to_datetime(["2018-06-01", "2018-06-02", "2018-06-03"]),
            "tmax": [20, 21, 22],
            "tmin": [8, 9, 10],
            "tavg": [14, 15, 16],
            "prcp": [0, 0, 1],
            "srad": [400, 410, 390],
            "vp": [800, 810, 790],
            "swe": [0, 0, 0],
        }
    )


def test_report_on_t_plus_1_labels_prediction_date_t():
    fires = pd.DataFrame(
        {
            "TRM": ["100"],
            "fire_id": ["F1"],
            "event_date": pd.to_datetime(["2018-06-02"]),
        }
    )
    panel = build_township_day_dataset(_weather(), fires, pd.DataFrame({"TRM": ["100"]}))
    labeled = panel.set_index("date")["reported_next_day"]
    assert int(labeled.loc["2018-06-01"]) == 1
    assert int(labeled.loc["2018-06-02"]) == 0
    assert int(labeled.loc["2018-06-03"]) == 0


def test_same_day_report_is_not_the_target_for_that_day():
    labels = next_day_report_labels(
        pd.DataFrame(
            {
                "TRM": ["100"],
                "event_date": pd.to_datetime(["2018-06-02"]),
            }
        )
    )
    assert labels.loc[0, "date"] == pd.Timestamp("2018-06-01")
    assert labels.loc[0, "report_date"] == pd.Timestamp("2018-06-02")


def test_multiple_fires_same_township_date_collapse_to_one_positive():
    fires = pd.DataFrame(
        {
            "TRM": ["100", "100"],
            "fire_id": ["F1", "F2"],
            "event_date": pd.to_datetime(["2018-06-03", "2018-06-03"]),
        }
    )
    panel = build_township_day_dataset(_weather(), fires, pd.DataFrame({"TRM": ["100"]}))
    row = panel.set_index("date").loc["2018-06-02"]
    assert int(row["reported_next_day"]) == 1
    assert int(row["n_reports_next_day"]) == 2
    assert panel["date"].is_unique or panel.duplicated(["TRM", "date"]).sum() == 0


def test_days_without_reports_remain_negative():
    fires = pd.DataFrame(
        {
            "TRM": ["100"],
            "fire_id": ["F1"],
            "event_date": pd.to_datetime(["2018-06-02"]),
        }
    )
    panel = build_township_day_dataset(_weather(), fires, pd.DataFrame({"TRM": ["100"]}))
    assert int(panel.set_index("date").loc["2018-06-03", "reported_next_day"]) == 0


def test_invalid_trm_fires_are_excluded_from_labels():
    weather = pd.concat(
        [
            _weather(),
            pd.DataFrame(
                {
                    "TRM": ["200"],
                    "date": pd.to_datetime(["2018-06-01"]),
                    "tmax": [1],
                    "tmin": [0],
                    "tavg": [0.5],
                    "prcp": [0],
                    "srad": [1],
                    "vp": [1],
                    "swe": [0],
                }
            ),
        ],
        ignore_index=True,
    )
    fires = pd.DataFrame(
        {
            "TRM": [None, " "],
            "fire_id": ["F1", "F2"],
            "event_date": pd.to_datetime(["2018-06-02", "2018-06-02"]),
        }
    )
    panel = build_township_day_dataset(weather, fires, pd.DataFrame({"TRM": ["100", "200"]}))
    assert panel["reported_next_day"].sum() == 0


def test_duplicate_weather_township_dates_are_rejected():
    weather = pd.concat([_weather(), _weather().iloc[[0]]], ignore_index=True)
    fires = pd.DataFrame(columns=["TRM", "fire_id", "event_date"])
    with pytest.raises(ValueError, match="duplicate"):
        build_township_day_dataset(weather, fires, pd.DataFrame({"TRM": ["100"]}))


def _daily_weather(trm: str, start: str, periods: int, tmax_start: float = 10.0) -> pd.DataFrame:
    dates = pd.date_range(start, periods=periods, freq="D")
    tmax = [tmax_start + i for i in range(periods)]
    tmin = [v - 8 for v in tmax]
    return pd.DataFrame(
        {
            "TRM": [trm] * periods,
            "date": dates,
            "tmax": tmax,
            "tmin": tmin,
            "tavg": [(a + b) / 2 for a, b in zip(tmax, tmin, strict=False)],
            "prcp": [0.0] * periods,
            "srad": [100.0] * periods,
            "vp": [400.0] * periods,
            "swe": [0.0] * periods,
        }
    )


def test_full_township_date_grid_row_count():
    weather = pd.concat(
        [
            _daily_weather("022085", "2006-01-01", 365),
            _daily_weather("023115", "2006-01-01", 365),
        ],
        ignore_index=True,
    )
    fires = pd.DataFrame(columns=["TRM", "fire_id", "event_date"])
    panel = build_township_day_dataset(
        weather, fires, pd.DataFrame({"TRM": ["022085", "023115"]})
    )
    assert len(panel) == 2 * 214
    assert panel["TRM"].nunique() == 2
    assert panel.duplicated(["TRM", "date"]).sum() == 0
    assert panel["date"].min() == pd.Timestamp("2006-04-01")
    assert panel["date"].max() == pd.Timestamp("2006-10-31")
    assert int((panel["date"].dt.month == 3).sum()) == 0
    assert int((panel["date"].dt.month == 11).sum()) == 0


def test_october_31_uses_november_1_reports():
    weather = _daily_weather("022085", "2006-01-01", 365)
    fires = pd.DataFrame(
        {
            "TRM": ["022085"],
            "fire_id": ["2006-N1"],
            "event_date": pd.to_datetime(["2006-11-01"]),
        }
    )
    panel = build_township_day_dataset(weather, fires, pd.DataFrame({"TRM": ["022085"]}))
    row = panel.set_index("date").loc["2006-10-31"]
    assert int(row["reported_next_day"]) == 1
    assert int(row["n_reports_next_day"]) == 1


def test_april_1_lags_use_march_not_october():
    weather = _daily_weather("022085", "2006-01-01", 365, tmax_start=0.0)
    fires = pd.DataFrame(columns=["TRM", "fire_id", "event_date"])
    panel = build_township_day_dataset(weather, fires, pd.DataFrame({"TRM": ["022085"]}))
    april = panel.set_index("date").loc["2006-04-01"]
    march_31 = weather.set_index("date").loc["2006-03-31"]
    oct_31 = weather.set_index("date").loc["2006-10-31"]
    assert april["tmax_lag1"] == march_31["tmax"]
    assert april["tmax_lag1"] != oct_31["tmax"]
    march_slice = weather[weather["date"].between("2006-03-26", "2006-04-01")]
    assert april["tmax_roll7"] == pytest.approx(float(march_slice["tmax"].mean()))


def test_no_t_plus_1_weather_in_features():
    weather = _daily_weather("022085", "2006-06-01", 10, tmax_start=1.0)
    fires = pd.DataFrame(columns=["TRM", "fire_id", "event_date"])
    panel = build_township_day_dataset(weather, fires, pd.DataFrame({"TRM": ["022085"]}))
    day = panel.set_index("date").loc["2006-06-05"]
    nxt = weather.set_index("date").loc["2006-06-06"]
    assert day["tmax"] != nxt["tmax"]
    assert day["tmax_lag1"] == weather.set_index("date").loc["2006-06-04", "tmax"]
    assert nxt["tmax"] not in {day["tmax"], day["tmax_lag1"], day["tmax_roll3"]}


def test_no_cross_township_lag_contamination():
    a = _daily_weather("022085", "2006-03-25", 20, tmax_start=0.0)
    b = _daily_weather("023115", "2006-03-25", 20, tmax_start=100.0)
    weather = pd.concat([a, b], ignore_index=True)
    panel = build_township_day_dataset(
        weather,
        pd.DataFrame(columns=["TRM", "fire_id", "event_date"]),
        pd.DataFrame({"TRM": ["022085", "023115"]}),
    )
    a_apr = panel[(panel["TRM"] == "022085") & (panel["date"] == "2006-04-01")].iloc[0]
    b_apr = panel[(panel["TRM"] == "023115") & (panel["date"] == "2006-04-01")].iloc[0]
    assert a_apr["tmax_lag1"] == a.set_index("date").loc["2006-03-31", "tmax"]
    assert b_apr["tmax_lag1"] == b.set_index("date").loc["2006-03-31", "tmax"]
    assert a_apr["tmax_lag1"] != b_apr["tmax_lag1"]


def test_temporal_split_boundaries():
    weather = pd.concat(
        [
            _daily_weather("022085", "2020-01-01", 366),
            _daily_weather("022085", "2021-01-01", 365),
            _daily_weather("022085", "2023-01-01", 365),
        ],
        ignore_index=True,
    )
    panel = build_township_day_dataset(
        weather,
        pd.DataFrame(columns=["TRM", "fire_id", "event_date"]),
        pd.DataFrame({"TRM": ["022085"]}),
    )
    assert set(panel.loc[panel["date"].dt.year == 2020, "split"]) == {"train"}
    assert set(panel.loc[panel["date"].dt.year == 2021, "split"]) == {"validation"}
    assert set(panel.loc[panel["date"].dt.year == 2023, "split"]) == {"test"}
    assert "year" not in feature_columns(panel)
    assert "split" not in feature_columns(panel)
    assert "n_reports_next_day" not in feature_columns(panel)


def test_feature_columns_exclude_target_leakage():
    panel = build_township_day_dataset(
        _weather(),
        pd.DataFrame(
            {
                "TRM": ["100"],
                "fire_id": ["F1"],
                "event_date": pd.to_datetime(["2018-06-02"]),
            }
        ),
        pd.DataFrame({"TRM": ["100"]}),
    )
    feats = feature_columns(panel)
    for banned in ("year", "split", "n_reports_next_day", "report_date", "reported_next_day", "TRM"):
        assert banned not in feats
    assert "reported_next_day" in panel.columns


def test_unexpected_township_in_study_without_weather_is_rejected():
    weather = _weather()
    with pytest.raises(ValueError, match="missing approved townships"):
        build_township_day_dataset(
            weather,
            pd.DataFrame(columns=["TRM", "fire_id", "event_date"]),
            pd.DataFrame({"TRM": ["100", "022085"]}),
        )


def test_weather_sidecar_must_be_complete(tmp_path):
    sidecar = tmp_path / "weather.completeness.json"
    sidecar.write_text('{"complete": false, "issues": ["missing"]}', encoding="utf-8")
    with pytest.raises(ValueError, match="not marked complete"):
        build_township_day_dataset(
            _weather(),
            pd.DataFrame(columns=["TRM", "fire_id", "event_date"]),
            pd.DataFrame({"TRM": ["100"]}),
            weather_sidecar=sidecar,
        )


def test_output_is_deterministic(tmp_path):
    weather = _daily_weather("022085", "2006-03-01", 80)
    fires = pd.DataFrame(
        {
            "TRM": ["022085", "022085"],
            "fire_id": ["a", "b"],
            "event_date": pd.to_datetime(["2006-04-02", "2006-04-02"]),
        }
    )
    study = pd.DataFrame({"TRM": ["022085"]})
    first = build_township_day_dataset(weather, fires, study)
    second = build_township_day_dataset(weather, fires, study)
    pd.testing.assert_frame_equal(first, second)
    dest = tmp_path / "panel.parquet"
    build_township_day_dataset(weather, fires, study, output_path=dest)
    with pytest.raises(FileExistsError):
        build_township_day_dataset(weather, fires, study, output_path=dest)
    build_township_day_dataset(weather, fires, study, output_path=dest, overwrite=True)
    assert dest.exists()


def test_incident_weather_fields_are_not_model_features():
    weather = _weather().assign(TEMPERATURE=99)
    fires = pd.DataFrame(columns=["TRM", "fire_id", "event_date"])
    panel = build_township_day_dataset(weather, fires, pd.DataFrame({"TRM": ["100"]}))
    assert "TEMPERATURE" not in feature_columns(panel)
    assert "TEMPERATURE" not in panel.columns

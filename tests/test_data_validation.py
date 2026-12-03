import pandas as pd

from wildfirewatch.data.cleaners import clean_wildfire_records
from wildfirewatch.data.validators import validate_wildfire_frame
from wildfirewatch.utils.config_validation import validate_configs


def test_validate_detects_missing_columns():
    report = validate_wildfire_frame(pd.DataFrame({"FIRE_NUMBER": [1]}))
    assert "YEAR" in report.missing_required
    assert "REPORTED_DATE" in report.missing_required
    assert not report.ok


def test_configs_are_internally_consistent():
    assert validate_configs() == []


def test_clean_drops_out_of_province_points():
    raw = pd.DataFrame(
        {
            "FIRE_NUMBER": ["A", "B"],
            "YEAR": [2010, 2010],
            "LATITUDE": [55.0, 10.0],
            "LONGITUDE": [-115.0, 0.0],
            "REPORTED_DATE": ["2010-06-01", "2010-06-02"],
        }
    )
    cleaned = clean_wildfire_records(raw)
    assert list(cleaned["fire_id"]) == ["2010-A"]


def test_event_date_uses_reported_date_only():
    raw = pd.DataFrame(
        {
            "FIRE_NUMBER": ["A"],
            "YEAR": [2010],
            "LATITUDE": [55.0],
            "LONGITUDE": [-115.0],
            "REPORTED_DATE": ["2010-06-10"],
            "DISCOVERED_DATE": ["2010-06-08"],
            "FIRE_START_DATE": ["2010-06-07"],
        }
    )
    cleaned = clean_wildfire_records(raw)
    assert cleaned.loc[0, "event_date"] == pd.Timestamp("2010-06-10")
    assert not cleaned.loc[0, "reported_date_missing"]


def test_year_mismatch_is_flagged_not_silently_fixed():
    raw = pd.DataFrame(
        {
            "FIRE_NUMBER": ["A"],
            "YEAR": [2011],
            "LATITUDE": [55.0],
            "LONGITUDE": [-115.0],
            "REPORTED_DATE": ["2010-12-31 23:00"],
        }
    )
    cleaned = clean_wildfire_records(raw)
    assert len(cleaned) == 1
    assert bool(cleaned.loc[0, "year_matches_reported"]) is False

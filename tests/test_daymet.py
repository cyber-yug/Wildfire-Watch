from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import requests

from wildfirewatch.weather.daymet_client import (
    daymet_dates_for_year,
    fetch_daymet_pixel,
    parse_daymet_csv,
    parse_daymet_provenance,
    request_with_retry,
)
from wildfirewatch.weather.downloader import download_one_township, download_study_area_weather
from wildfirewatch.weather.preprocessing import process_daymet_files
from wildfirewatch.weather.validation import validate_combined_weather, validate_daymet_frame

SAMPLE_HEADER = """Latitude: 54.893123
Longitude: -111.454981
(x,y): 123456.0,789012.0
Tile: 11979
Elevation: 512
Version_software: 4.0 Version_data: 4.1

year,yday,tmax (deg c),tmin (deg c),prcp (mm/day),srad (W/m^2),vp (Pa),swe (kg/m^2)
"""


def _row(year: int, yday: int, tmax: float = 10.0) -> str:
    return f"{year},{yday},{tmax},{tmax-8:.1f},0.0,120.0,400.0,0.0"


def sample_csv(rows: list[str]) -> str:
    return SAMPLE_HEADER + "\n".join(rows) + "\n"


class FakeResponse:
    def __init__(self, status_code: int, text: str = "", headers: dict | None = None):
        self.status_code = status_code
        self.text = text
        self.headers = headers or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


class FakeSession:
    def __init__(self, responses: list[FakeResponse]):
        self._responses = list(responses)
        self.calls = 0

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        if not self._responses:
            raise AssertionError("Unexpected Daymet request")
        return self._responses.pop(0)

    def close(self) -> None:
        return None


def test_parse_metadata_and_daily_columns():
    text = sample_csv([_row(2006, 1), _row(2006, 2)])
    parsed = parse_daymet_csv(text)
    assert "54.893123" in parsed.metadata["Latitude"]
    assert list(parsed.frame["date"].dt.strftime("%Y-%m-%d")) == ["2006-01-01", "2006-01-02"]
    assert {"tmin", "tmax", "prcp", "vp", "srad", "swe"} <= set(parsed.frame.columns)


def test_leap_year_includes_feb29_and_omits_dec31():
    dates = daymet_dates_for_year(2020)
    assert len(dates) == 365
    assert pd.Timestamp("2020-02-29") in dates
    assert pd.Timestamp("2020-12-31") not in dates
    text = sample_csv([_row(2020, 60), _row(2020, 365)])
    parsed = parse_daymet_csv(text)
    assert parsed.frame["date"].iloc[0] == pd.Timestamp("2020-02-29")
    assert parsed.frame["date"].iloc[1] == pd.Timestamp("2020-12-30")
    report = validate_daymet_frame(
        parsed.frame, start_year=2020, end_year=2020, require_complete_calendar=False
    )
    assert not any("31 December" in item for item in report.issues)


def test_non_leap_year_december_31():
    dates = daymet_dates_for_year(2006)
    assert pd.Timestamp("2006-12-31") in dates
    parsed = parse_daymet_csv(sample_csv([_row(2006, 365)]))
    assert parsed.frame["date"].iloc[0] == pd.Timestamp("2006-12-31")


def test_retries_on_503_then_succeeds():
    body = sample_csv([_row(2006, 1)])
    session = FakeSession([FakeResponse(503, "busy"), FakeResponse(200, body)])
    sleeps: list[float] = []
    response = request_with_retry(
        session, {"lat": "1"}, max_retries=3, backoff_seconds=0.5, sleep_fn=sleeps.append
    )
    assert response.status_code == 200
    assert session.calls == 2
    assert sleeps == [0.5]


def test_fetch_records_error_without_raising():
    session = FakeSession([FakeResponse(404, "missing")] * 3)
    result = fetch_daymet_pixel(
        54.0, -115.0, 2006, 2006, session=session, max_retries=2, sleep_fn=lambda _: None
    )
    assert result.error
    assert result.parsed is None


def test_noncontiguous_years_are_not_treated_as_a_filled_range():
    text = sample_csv(
        [_row(2006, yday) for yday in range(1, 366)] + [_row(2008, yday) for yday in range(1, 366)]
    )
    parsed = parse_daymet_csv(text)
    report = validate_daymet_frame(
        parsed.frame, years=[2006, 2008], require_complete_calendar=True
    )
    assert report.ok
    assert "2007" not in " ".join(report.missing_dates)


def test_missing_observations_are_reported_not_filled():
    parsed = parse_daymet_csv(sample_csv([_row(2006, 1), _row(2006, 3)]))
    report = validate_daymet_frame(
        parsed.frame, start_year=2006, end_year=2006, require_complete_calendar=True
    )
    assert not report.ok
    assert "2006-01-02" in report.missing_dates
    assert len(parsed.frame) == 2


def test_duplicate_dates_fail_validation():
    parsed = parse_daymet_csv(sample_csv([_row(2006, 1), _row(2006, 1)]))
    report = validate_daymet_frame(
        parsed.frame, start_year=2006, end_year=2006, require_complete_calendar=False
    )
    assert any("duplicate" in item for item in report.issues)


def test_interrupted_partial_file_is_replaced(tmp_path, monkeypatch):
    monkeypatch.setattr("wildfirewatch.weather.downloader.weather_root", lambda: tmp_path)
    partial = tmp_path / "raw_responses" / "068104.txt.partial"
    partial.parent.mkdir(parents=True)
    partial.write_text("truncated", encoding="utf-8")
    body = sample_csv([_row(2006, yday) for yday in range(1, 366)])
    session = FakeSession([FakeResponse(200, body)])
    record = download_one_township(
        "68104",
        54.89,
        -111.45,
        start_year=2006,
        end_year=2006,
        variables=["tmin", "tmax", "prcp", "vp", "srad", "swe"],
        timeout=30,
        max_retries=1,
        backoff_seconds=0.1,
        session=session,
        sleep_fn=lambda _: None,
        force=True,
    )
    assert record["status"] == "success"
    assert record["TRM"] == "068104"
    assert not partial.exists()
    assert (tmp_path / "raw_responses" / "068104.txt").exists()
    assert (tmp_path / "extracts" / "068104.csv").exists()


def test_manifest_recovery_skips_successful_download(tmp_path, monkeypatch):
    monkeypatch.setattr("wildfirewatch.weather.downloader.weather_root", lambda: tmp_path)
    body = sample_csv([_row(2006, yday) for yday in range(1, 366)])
    first = FakeSession([FakeResponse(200, body)])
    townships = pd.DataFrame(
        {"TRM": ["068104"], "latitude": [54.89], "longitude": [-111.45]}
    )
    download_study_area_weather(
        townships,
        pause_seconds=0,
        start_year=2006,
        end_year=2006,
        session=first,
        sleep_fn=lambda _: None,
    )
    second = FakeSession([])
    manifest = download_study_area_weather(
        townships,
        pause_seconds=0,
        start_year=2006,
        end_year=2006,
        session=second,
        sleep_fn=lambda _: None,
    )
    assert second.calls == 0
    assert manifest.iloc[0]["status"] == "success"
    assert manifest.iloc[0]["TRM"] == "068104"


def test_combined_duplicates_are_rejected(tmp_path):
    frame = pd.DataFrame(
        {
            "TRM": ["068104", "068104"],
            "date": pd.to_datetime(["2006-01-01", "2006-01-01"]),
            "tmin": [-10, -10],
            "tmax": [0, 0],
            "prcp": [0, 0],
            "vp": [300, 300],
            "srad": [100, 100],
            "swe": [0, 0],
        }
    )
    report = validate_combined_weather(frame)
    assert not report.ok
    path = tmp_path / "068104.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        process_daymet_files(tmp_path, write=True)


def test_software_version_is_not_dataset_v4r1():
    headers = [
        "Latitude: 54.893123  Longitude: -111.454981",
        "All years; all variables; Daymet Software Version 4.0",
        "How to cite: Thornton; M.M. 2022. Daymet: Daily Surface Weather Data "
        "on a 1-km Grid for North America; Version 4 R1. ORNL DAAC. "
        "https://doi.org/10.3334/ORNLDAAC/2129",
    ]
    provenance = parse_daymet_provenance(headers)
    assert provenance["daymet_software_version"] == "4.0"
    assert provenance["dataset_release"] == "Version 4 R1"
    assert provenance["dataset_doi"] == "10.3334/ORNLDAAC/2129"
    assert provenance["daymet_software_version"] != provenance["dataset_release"]


def test_extra_input_columns_are_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr("wildfirewatch.weather.downloader.weather_root", lambda root=None: Path(root) if root is not None else tmp_path)
    body = sample_csv([_row(2006, yday) for yday in range(1, 366)])
    session = FakeSession([FakeResponse(200, body)])
    townships = pd.DataFrame(
        {
            "TRM": ["068104"],
            "latitude": [54.89],
            "longitude": [-111.45],
            "role": ["activity"],
            "selection_reason": ["unit-test"],
        }
    )
    manifest = download_study_area_weather(
        townships,
        pause_seconds=0,
        start_year=2006,
        end_year=2006,
        session=session,
        sleep_fn=lambda _: None,
        output_root=tmp_path,
    )
    assert manifest.iloc[0]["status"] == "success"


def test_output_root_does_not_write_to_default(tmp_path, monkeypatch):
    default_root = tmp_path / "default"
    default_root.mkdir()
    monkeypatch.setattr("wildfirewatch.weather.downloader.weather_root", lambda root=None: Path(root) if root is not None else default_root)
    isolated = tmp_path / "pilot"
    bodies = [FakeResponse(200, sample_csv([_row(year, yday) for yday in range(1, 366)])) for year in (2006, 2008)]
    session = FakeSession(bodies)
    townships = pd.DataFrame({"TRM": ["022085"], "latitude": [50.88], "longitude": [-115.04]})
    download_study_area_weather(
        townships,
        pause_seconds=0,
        years=[2006, 2008],
        session=session,
        sleep_fn=lambda _: None,
        output_root=isolated,
    )
    assert (isolated / "extracts" / "022085.csv").exists()
    assert (isolated / "raw_responses" / "022085_2006.txt").exists()
    assert not (default_root / "extracts" / "022085.csv").exists()


def test_manifest_paths_are_project_relative(tmp_path, monkeypatch):
    monkeypatch.setattr("wildfirewatch.weather.downloader.weather_root", lambda: tmp_path)
    body = sample_csv([_row(2006, yday) for yday in range(1, 366)])
    session = FakeSession([FakeResponse(200, body)])
    record = download_one_township(
        "68104",
        54.89,
        -111.45,
        start_year=2006,
        end_year=2006,
        variables=["tmin", "tmax", "prcp", "vp", "srad", "swe"],
        timeout=30,
        max_retries=1,
        backoff_seconds=0.1,
        session=session,
        sleep_fn=lambda _: None,
        force=True,
    )
    for key in ("raw_path", "extract_path"):
        value = record[key].replace("\\", "/")
        assert ":" not in value
        assert not value.startswith("/")
        assert "OneDrive" not in value
        assert Path(value).is_absolute() is False


def test_leading_zero_trm_survives_csv_and_parquet(tmp_path):
    frame = pd.DataFrame(
        {
            "TRM": pd.Series(["068104"] * 365, dtype="string"),
            "date": pd.date_range("2006-01-01", periods=365, freq="D"),
            "tmin": -10.0,
            "tmax": 0.0,
            "prcp": 0.0,
            "vp": 300.0,
            "srad": 100.0,
            "swe": 0.0,
        }
    )
    csv_path = tmp_path / "068104.csv"
    frame.to_csv(csv_path, index=False)
    inferred = pd.read_csv(csv_path)
    assert str(inferred["TRM"].iloc[0]) in {"68104", "068104"}
    weather = process_daymet_files(tmp_path, write=False)
    assert str(weather["TRM"].dtype) == "string"
    assert weather["TRM"].unique().tolist() == ["068104"]
    dest = tmp_path / "township_daily_weather.parquet"
    weather.to_parquet(dest, index=False)
    roundtrip = pd.read_parquet(dest)
    assert str(roundtrip["TRM"].dtype) == "string"
    assert roundtrip["TRM"].iloc[0] == "068104"
    assert len(str(roundtrip["TRM"].iloc[0])) == 6


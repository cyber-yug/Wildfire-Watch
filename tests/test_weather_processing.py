from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from wildfirewatch.weather.daymet_client import daymet_dates_for_year
from wildfirewatch.weather.preprocessing import build_full_daymet_input, process_daymet_files
from wildfirewatch.weather.validation import (
    FULL_STUDY_AREA_EXPECTED_ROWS,
    resolve_extract_directory,
    validate_daymet_frame,
    validate_study_area_extracts,
)


VARIABLES = ["tmin", "tmax", "prcp", "vp", "srad", "swe"]


def _year_frame(trm: str, year: int) -> pd.DataFrame:
    dates = daymet_dates_for_year(year)
    return pd.DataFrame(
        {
            "TRM": pd.Series([trm] * len(dates), dtype="string"),
            "date": dates,
            "year": dates.year,
            "tmin": -5.0,
            "tmax": 10.0,
            "prcp": 0.0,
            "vp": 400.0,
            "srad": 120.0,
            "swe": 0.0,
        }
    )


def _write_extract(directory: Path, trm: str, years: list[int]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    frame = pd.concat([_year_frame(trm, year) for year in years], ignore_index=True)
    path = directory / f"{trm}.csv"
    frame.to_csv(path, index=False)
    return path


def _write_manifest(root: Path, rows: list[dict]) -> Path:
    path = root / "manifest.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_expected_full_row_count_is_554800():
    assert FULL_STUDY_AREA_EXPECTED_ROWS == 76 * 20 * 365 == 554_800


def test_explicit_input_and_output_paths(tmp_path):
    root = tmp_path / "study_area_full"
    extracts = root / "extracts"
    _write_extract(extracts, "022085", [2006])
    _write_manifest(
        root,
        [{"TRM": "022085", "successful_years": "2006", "n_days": 365}],
    )
    dest = tmp_path / "out" / "weather.parquet"
    weather = process_daymet_files(
        root,
        write=True,
        dest=dest,
        expected_townships=pd.Series(["022085"]),
        year_start=2006,
        year_end=2006,
    )
    assert dest.exists()
    assert dest.with_name("weather.completeness.json").exists()
    assert len(weather) == 365
    assert weather["TRM"].tolist()[0] == "022085"


def test_invalid_input_path_does_not_fall_back_to_default(tmp_path):
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        resolve_extract_directory(missing)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="default extract directory was not used"):
        resolve_extract_directory(empty)


def test_unexpected_trm_is_rejected(tmp_path):
    extracts = tmp_path / "extracts"
    _write_extract(extracts, "099999", [2006])
    _write_extract(extracts, "022085", [2006])
    _write_manifest(
        tmp_path,
        [
            {"TRM": "022085", "successful_years": "2006", "n_days": 365},
            {"TRM": "099999", "successful_years": "2006", "n_days": 365},
        ],
    )
    report = validate_study_area_extracts(
        extracts,
        expected_trms=["022085"],
        year_start=2006,
        year_end=2006,
    )
    assert "099999" in report.unexpected_trms
    assert not report.complete
    with pytest.raises(ValueError, match="unexpected"):
        process_daymet_files(
            tmp_path,
            write=True,
            dest=tmp_path / "should_not_write.parquet",
            expected_townships=pd.Series(["022085"]),
            year_start=2006,
            year_end=2006,
            allow_incomplete=True,
        )
    assert not (tmp_path / "should_not_write.parquet").exists()


def test_missing_township_and_year_are_reported(tmp_path):
    extracts = tmp_path / "extracts"
    _write_extract(extracts, "022085", [2006])
    _write_manifest(tmp_path, [{"TRM": "022085", "successful_years": "2006", "n_days": 365}])
    report = validate_study_area_extracts(
        extracts,
        expected_trms=["022085", "023115"],
        year_start=2006,
        year_end=2008,
    )
    assert report.missing_trms == ["023115"]
    assert report.missing_years["022085"] == [2007, 2008]
    assert not report.complete
    dest = tmp_path / "diagnostic.parquet"
    with pytest.raises(ValueError, match="incomplete"):
        process_daymet_files(
            tmp_path,
            write=True,
            dest=dest,
            expected_townships=pd.Series(["022085", "023115"]),
            year_start=2006,
            year_end=2008,
        )
    weather = process_daymet_files(
        tmp_path,
        write=True,
        dest=dest,
        expected_townships=pd.Series(["022085", "023115"]),
        year_start=2006,
        year_end=2008,
        allow_incomplete=True,
    )
    completeness = dest.with_name("diagnostic.completeness.json")
    assert completeness.exists()
    payload = json.loads(completeness.read_text(encoding="utf-8"))
    assert payload["complete"] is False
    assert "023115" in payload["missing_trms"]
    assert len(weather) == 365


def test_duplicate_dates_are_rejected(tmp_path):
    extracts = tmp_path / "extracts"
    extracts.mkdir()
    frame = _year_frame("022085", 2006)
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    frame.to_csv(extracts / "022085.csv", index=False)
    with pytest.raises(ValueError, match="duplicate"):
        process_daymet_files(tmp_path, write=True, dest=tmp_path / "dup.parquet")


def test_leap_year_keeps_api_calendar():
    dates = daymet_dates_for_year(2008)
    assert pd.Timestamp("2008-02-29") in dates
    assert pd.Timestamp("2008-12-31") not in dates
    assert pd.Timestamp("2008-12-30") in dates
    assert len(dates) == 365
    frame = _year_frame("022085", 2008)
    report = validate_daymet_frame(frame, years=[2008], variables=VARIABLES)
    assert report.ok
    invented = pd.concat(
        [
            frame,
            pd.DataFrame(
                {
                    "TRM": ["022085"],
                    "date": [pd.Timestamp("2008-12-31")],
                    "tmin": [-5.0],
                    "tmax": [10.0],
                    "prcp": [0.0],
                    "vp": [400.0],
                    "srad": [120.0],
                    "swe": [0.0],
                }
            ),
        ],
        ignore_index=True,
    )
    bad = validate_daymet_frame(invented, years=[2008], variables=VARIABLES)
    assert any("31 December" in item or "unexpected dates" in item for item in bad.issues)


def test_manifest_inconsistent_with_extract(tmp_path):
    extracts = tmp_path / "extracts"
    _write_extract(extracts, "022085", [2006])
    _write_manifest(
        tmp_path,
        [{"TRM": "022085", "successful_years": "2006;2008", "n_days": 1}],
    )
    report = validate_study_area_extracts(
        extracts,
        expected_trms=["022085"],
        year_start=2006,
        year_end=2006,
    )
    assert report.manifest_issues
    assert not report.complete


def test_default_processing_path_still_reads_extract_dir(tmp_path, monkeypatch):
    extracts = tmp_path / "default_extracts"
    _write_extract(extracts, "068104", [2006])
    monkeypatch.setattr(
        "wildfirewatch.weather.downloader.extract_dir",
        lambda root=None: extracts,
    )
    dest = tmp_path / "township_daily_weather.parquet"
    weather = process_daymet_files(write=True, dest=dest)
    assert dest.exists()
    assert weather["TRM"].unique().tolist() == ["068104"]
    assert len(weather) == 365


def test_full_daymet_input_matches_approved_centroids(tmp_path):
    dest = tmp_path / "daymet_study_area_full_input.csv"
    frame = build_full_daymet_input(dest)
    assert dest.exists()
    assert list(frame.columns) == ["TRM", "latitude", "longitude"]
    assert len(frame) == 76
    assert frame["TRM"].nunique() == 76
    assert frame["TRM"].str.fullmatch(r"\d{6}").all()
    approved = pd.read_csv(
        "data/processed/spatial/final_study_area_townships.csv", dtype={"TRM": "string"}
    )
    from wildfirewatch.utils.identifiers import pad_ats_trm
    from wildfirewatch.spatial.township import load_township_centroids

    approved["TRM"] = pad_ats_trm(approved["TRM"])
    assert set(frame["TRM"]) == set(approved["TRM"])
    centroids = load_township_centroids().set_index("TRM")
    for row in frame.itertuples(index=False):
        assert row.latitude == centroids.loc[row.TRM, "latitude"]
        assert row.longitude == centroids.loc[row.TRM, "longitude"]

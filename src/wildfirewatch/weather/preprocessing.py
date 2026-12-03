from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from wildfirewatch.utils.identifiers import pad_ats_trm
from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import data_config, project_config, resolve_path
from wildfirewatch.weather.validation import (
    StudyAreaExtractReport,
    load_approved_study_area_townships,
    resolve_extract_directory,
    validate_combined_weather,
    validate_daymet_frame,
    validate_study_area_extracts,
)

logger = get_logger(__name__)

CORE_VARIABLES = ["tmin", "tmax", "prcp", "vp", "srad", "swe"]


def process_daymet_files(
    raw_dir: Path | None = None,
    *,
    write: bool = True,
    dest: Path | None = None,
    expected_townships: Path | str | pd.Series | None = None,
    year_start: int | None = None,
    year_end: int | None = None,
    allow_incomplete: bool = False,
    completeness_path: Path | None = None,
) -> pd.DataFrame:
    """Combine validated township extracts to a Parquet panel.

    Missing days are not interpolated. Duplicate township-date rows fail
    validation rather than being silently dropped.

    ``raw_dir`` may be an extract folder or a download root containing
    ``extracts/``. An explicit path that does not exist is an error and does
    not fall back to the default Daymet directory.
    """
    cfg = data_config()["weather"]
    source_dir = resolve_extract_directory(raw_dir)
    files = sorted(source_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No Daymet extract CSVs in {source_dir}")

    frames: list[pd.DataFrame] = []
    failures: list[str] = []
    variables = list(cfg.get("variables", CORE_VARIABLES))
    cfg_start = int(year_start if year_start is not None else cfg["year_start"])
    cfg_end = int(year_end if year_end is not None else cfg["year_end"])
    for path in files:
        df = pd.read_csv(path, dtype={"TRM": "string"}, parse_dates=["date"])
        df["TRM"] = pad_ats_trm(df["TRM"])
        years = pd.to_datetime(df["date"]).dt.year.dropna().astype(int)
        years_present = sorted({int(year) for year in years})
        report = validate_daymet_frame(
            df,
            start_year=int(years.min()) if len(years) else cfg_start,
            end_year=int(years.max()) if len(years) else cfg_end,
            years=years_present or None,
            variables=variables,
            require_complete_calendar=True,
        )
        if report.issues:
            logger.warning("%s validation issues: %s", path.name, report.issues)
            failures.append(f"{path.name}: {'; '.join(report.issues)}")
        keep = ["TRM", "date"] + [col for col in CORE_VARIABLES if col in df.columns]
        frames.append(df[keep])

    weather = pd.concat(frames, ignore_index=True)
    weather["TRM"] = pad_ats_trm(weather["TRM"])
    weather = weather.sort_values(["TRM", "date"]).reset_index(drop=True)
    combined = validate_combined_weather(weather)
    if combined.issues:
        raise ValueError("Combined Daymet validation failed: " + "; ".join(combined.issues))
    if "tmax" in weather.columns and "tmin" in weather.columns:
        weather["tavg"] = (weather["tmax"] + weather["tmin"]) / 2

    study_report: StudyAreaExtractReport | None = None
    if expected_townships is not None:
        if isinstance(expected_townships, (str, Path)):
            expected_ids = load_approved_study_area_townships(expected_townships)["TRM"]
        else:
            expected_ids = pd.Series(list(expected_townships), dtype="string")
        study_report = validate_study_area_extracts(
            source_dir,
            expected_trms=expected_ids,
            year_start=cfg_start,
            year_end=cfg_end,
            variables=variables,
            manifest_path=source_dir.parent / "manifest.csv",
        )
        for item in study_report.issues:
            logger.warning("Study-area extract issue: %s", item)

    if write:
        blocking = list(failures)
        if study_report is not None and (
            study_report.unexpected_trms or study_report.file_trm_mismatches
        ):
            raise ValueError(
                "Extracts contain unexpected or mismatched TRMs: "
                + "; ".join(
                    study_report.unexpected_trms + study_report.file_trm_mismatches
                )
            )
        if study_report is not None and not study_report.complete and not allow_incomplete:
            raise ValueError(
                "Study-area Daymet extracts are incomplete; not writing a full dataset. "
                "Pass allow_incomplete=True for a diagnostic Parquet. Issues: "
                + " | ".join(study_report.issues[:8])
            )
        if study_report is None and blocking:
            raise ValueError(
                "Refusing to write Parquet until extract validation passes: "
                + " | ".join(blocking[:5])
            )
        if study_report is not None and blocking and not allow_incomplete:
            raise ValueError(
                "Refusing to write Parquet until extract validation passes: "
                + " | ".join(blocking[:5])
            )
        out_dir = resolve_path(project_config()["paths"]["processed"]) / "weather"
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = Path(dest) if dest is not None else out_dir / "township_daily_weather.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        weather.to_parquet(dest, index=False)
        logger.info("Wrote validated weather parquet %s (%s rows)", dest, len(weather))
        if study_report is not None:
            sidecar = completeness_path or dest.with_name(dest.stem + ".completeness.json")
            payload = study_report.to_dict()
            payload["parquet"] = str(dest)
            payload["extract_dir"] = str(source_dir)
            sidecar.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            logger.info(
                "Wrote completeness sidecar %s complete=%s", sidecar, study_report.complete
            )
    elif failures:
        logger.warning("%s extract files had validation warnings", len(failures))
    return weather


def build_full_daymet_input(
    dest: Path | None = None,
    *,
    study_area_path: Path | str | None = None,
) -> pd.DataFrame:
    """Write TRM/latitude/longitude for the 76 approved townships from official centroids."""
    from wildfirewatch.spatial.township import load_township_centroids

    approved = load_approved_study_area_townships(study_area_path)
    centroids = load_township_centroids()[["TRM", "latitude", "longitude"]]
    merged = approved[["TRM"]].merge(centroids, on="TRM", how="left")
    missing = merged[merged["latitude"].isna() | merged["longitude"].isna()]
    if len(missing):
        raise ValueError(
            "Approved townships missing official centroids: "
            + ", ".join(missing["TRM"].astype(str))
        )
    extra = set(pad_ats_trm(merged["TRM"])) - set(pad_ats_trm(approved["TRM"]))
    if extra:
        raise ValueError(f"Unexpected TRMs while building Daymet input: {sorted(extra)}")
    if len(merged) != len(approved):
        raise ValueError("Daymet input township count does not match the approved study area.")
    out = merged[["TRM", "latitude", "longitude"]].sort_values("TRM").reset_index(drop=True)
    out["TRM"] = pad_ats_trm(out["TRM"])
    dest = dest or resolve_path("data/interim/daymet_study_area_full_input.csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    logger.info("Wrote full Daymet input %s (%s townships)", dest, len(out))
    return out

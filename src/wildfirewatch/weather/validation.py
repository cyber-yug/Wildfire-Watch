from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path

import pandas as pd

from wildfirewatch.utils.identifiers import pad_ats_trm
from wildfirewatch.utils.paths import data_config, resolve_path
from wildfirewatch.weather.daymet_client import (
    DEFAULT_VARIABLES,
    expected_daymet_dates_for_years,
)

PLAUSIBLE_RANGES = {
    "tmin": (-80.0, 50.0),
    "tmax": (-70.0, 55.0),
    "prcp": (0.0, 400.0),
    "vp": (0.0, 6000.0),
    "srad": (0.0, 800.0),
    "swe": (0.0, 2000.0),
    "dayl": (0.0, 86400.0),
}


@dataclass
class WeatherValidationReport:
    n_rows: int
    issues: list[str] = field(default_factory=list)
    missing_dates: list[str] = field(default_factory=list)
    extra_dates: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues


def validate_daymet_frame(
    frame: pd.DataFrame,
    *,
    start_year: int | None = None,
    end_year: int | None = None,
    years: list[int] | None = None,
    variables: list[str] | None = None,
    require_complete_calendar: bool = True,
) -> WeatherValidationReport:
    """Validate parsed Daymet daily rows. Does not impute missing days."""
    variables = variables or list(DEFAULT_VARIABLES)
    issues: list[str] = []
    if years is None:
        if start_year is None or end_year is None:
            raise ValueError("validate_daymet_frame needs years or start_year and end_year.")
        calendar_years = list(range(int(start_year), int(end_year) + 1))
    else:
        calendar_years = sorted({int(year) for year in years})
    if frame.empty:
        return WeatherValidationReport(n_rows=0, issues=["No daily Daymet rows."])

    required = {"date", *variables}
    missing_cols = sorted(col for col in required if col not in frame.columns)
    if missing_cols:
        issues.append(f"Missing expected columns: {missing_cols}")

    dates = pd.to_datetime(frame["date"], errors="coerce") if "date" in frame.columns else pd.Series(dtype="datetime64[ns]")
    if dates.isna().any():
        issues.append(f"{int(dates.isna().sum())} rows have invalid dates.")

    n_dup = int(dates.dropna().duplicated().sum()) if len(dates) else 0
    if n_dup:
        issues.append(f"{n_dup} duplicate dates.")

    missing_dates: list[str] = []
    extra_dates: list[str] = []
    if require_complete_calendar and dates.notna().any():
        expected = expected_daymet_dates_for_years(calendar_years)
        observed = pd.DatetimeIndex(dates.dropna().unique()).normalize()
        missing = expected.difference(observed)
        extra = observed.difference(expected)
        missing_dates = [ts.strftime("%Y-%m-%d") for ts in missing]
        extra_dates = [ts.strftime("%Y-%m-%d") for ts in extra]
        if missing_dates:
            issues.append(
                f"{len(missing_dates)} missing Daymet dates "
                f"(not filled); first={missing_dates[0]}"
            )
        if extra_dates:
            issues.append(f"{len(extra_dates)} unexpected dates; first={extra_dates[0]}")

    if "tmin" in frame.columns and "tmax" in frame.columns:
        inverted = int((frame["tmax"] < frame["tmin"]).sum())
        if inverted:
            issues.append(f"{inverted} rows have tmax < tmin.")

    for column, (low, high) in PLAUSIBLE_RANGES.items():
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        n_null = int(values.isna().sum())
        if n_null:
            issues.append(f"{n_null} missing {column} values (not interpolated).")
        n_bad = int(((values < low) | (values > high)).sum())
        if n_bad:
            issues.append(f"{n_bad} {column} values outside [{low}, {high}].")

    for year in calendar_years:
        if not pd.Timestamp(year=year, month=1, day=1).is_leap_year:
            continue
        year_dates = dates[dates.dt.year == year]
        if year_dates.empty:
            continue
        if not ((year_dates.dt.month == 2) & (year_dates.dt.day == 29)).any():
            issues.append(f"Leap year {year} is missing 29 February.")
        if ((year_dates.dt.month == 12) & (year_dates.dt.day == 31)).any():
            issues.append(f"Leap year {year} incorrectly includes 31 December.")

    return WeatherValidationReport(
        n_rows=len(frame),
        issues=issues,
        missing_dates=missing_dates,
        extra_dates=extra_dates,
    )


def validate_combined_weather(frame: pd.DataFrame) -> WeatherValidationReport:
    issues: list[str] = []
    if frame.empty:
        return WeatherValidationReport(0, ["Combined weather table is empty."])
    if "TRM" not in frame.columns or "date" not in frame.columns:
        return WeatherValidationReport(len(frame), ["Combined table needs TRM and date."])
    n_dup = int(frame.duplicated(["TRM", "date"]).sum())
    if n_dup:
        issues.append(f"{n_dup} duplicate township-date rows.")
    n_blank = int(frame["TRM"].isna().sum())
    if n_blank:
        issues.append(f"{n_blank} rows have missing TRM.")
    return WeatherValidationReport(n_rows=len(frame), issues=issues)


FULL_STUDY_AREA_YEAR_START = 2006
FULL_STUDY_AREA_YEAR_END = 2025
FULL_STUDY_AREA_N_TOWNSHIPS = 76
FULL_STUDY_AREA_EXPECTED_ROWS = 76 * 20 * 365  # 554,800 Daymet days


@dataclass
class StudyAreaExtractReport:
    complete: bool
    expected_townships: int
    found_townships: int
    expected_years: list[int]
    expected_rows: int
    observed_rows: int
    missing_trms: list[str] = field(default_factory=list)
    unexpected_trms: list[str] = field(default_factory=list)
    invalid_trm_format: list[str] = field(default_factory=list)
    file_trm_mismatches: list[str] = field(default_factory=list)
    missing_years: dict[str, list[int]] = field(default_factory=dict)
    incomplete_years: dict[str, list[int]] = field(default_factory=dict)
    manifest_issues: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def load_approved_study_area_townships(path: Path | str | None = None) -> pd.DataFrame:
    """Authoritative 76-township membership from the finalized study-area CSV."""
    cfg = data_config()["study_area"]
    source = Path(path) if path is not None else resolve_path(cfg["township_list"])
    frame = pd.read_csv(source, dtype={"TRM": "string"})
    if "TRM" not in frame.columns:
        raise ValueError(f"{source} has no TRM column.")
    frame["TRM"] = pad_ats_trm(frame["TRM"])
    frame = frame.dropna(subset=["TRM"]).drop_duplicates(subset=["TRM"], keep="first")
    return frame.reset_index(drop=True)


def resolve_extract_directory(input_root: Path | str | None = None) -> Path:
    """Resolve CSV extract directory.

    ``None`` uses the default Daymet extract folder. An explicit path that is
    missing or contains no CSVs is an error; it does not fall back to default.
    """
    from wildfirewatch.weather.downloader import extract_dir

    if input_root is None:
        return extract_dir()
    path = Path(input_root)
    if not path.exists():
        raise FileNotFoundError(f"Specified Daymet input root does not exist: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"Specified Daymet input root is not a directory: {path}")
    nested = path / "extracts"
    if nested.is_dir() and any(nested.glob("*.csv")):
        return nested
    if any(path.glob("*.csv")):
        return path
    raise FileNotFoundError(
        f"No Daymet extract CSVs in {path} or {nested}. "
        "The default extract directory was not used."
    )


def _parse_year_list(value) -> list[int]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    years: list[int] = []
    for part in text.replace(",", ";").split(";"):
        part = part.strip()
        if part.isdigit():
            years.append(int(part))
    return years


def validate_study_area_extracts(
    extract_dir: Path | str,
    *,
    expected_trms: list[str] | pd.Series,
    year_start: int = FULL_STUDY_AREA_YEAR_START,
    year_end: int = FULL_STUDY_AREA_YEAR_END,
    variables: list[str] | None = None,
    manifest_path: Path | str | None = None,
) -> StudyAreaExtractReport:
    """Inventory extracts against approved study-area membership.

    Missing townships or years are reported. Observations are never filled.
    """
    variables = variables or list(DEFAULT_VARIABLES)
    expected = [str(trm) for trm in pad_ats_trm(pd.Series(list(expected_trms)))]
    expected_set = set(expected)
    years_needed = list(range(int(year_start), int(year_end) + 1))
    expected_rows = len(expected) * len(years_needed) * 365
    source = Path(extract_dir)
    issues: list[str] = []
    missing_trms: list[str] = []
    unexpected: list[str] = []
    invalid_format: list[str] = []
    mismatches: list[str] = []
    missing_years: dict[str, list[int]] = {}
    incomplete_years: dict[str, list[int]] = {}
    manifest_issues: list[str] = []
    observed_rows = 0
    found: set[str] = set()

    files = sorted(source.glob("*.csv")) if source.is_dir() else []
    for path in files:
        frame = pd.read_csv(path, dtype={"TRM": "string"}, parse_dates=["date"])
        if "TRM" not in frame.columns:
            issues.append(f"{path.name}: missing TRM column.")
            continue
        frame["TRM"] = pad_ats_trm(frame["TRM"])
        trms = [str(value) for value in frame["TRM"].dropna().unique()]
        stem = str(pad_ats_trm(pd.Series([path.stem])).iloc[0])
        if len(stem) != 6 or not stem.isdigit():
            invalid_format.append(stem)
        if len(trms) != 1:
            mismatches.append(f"{path.name}: expected one TRM, found {trms}")
            issues.append(f"{path.name} does not contain exactly one TRM.")
            continue
        trm = trms[0]
        found.add(trm)
        if trm != stem:
            mismatches.append(f"{path.name}: filename {stem} != content {trm}")
            issues.append(f"{path.name} TRM does not match filename.")
        if len(trm) != 6 or not trm.isdigit():
            invalid_format.append(trm)
            issues.append(f"{path.name}: TRM {trm!r} is not a six-digit identifier.")
        if trm not in expected_set:
            unexpected.append(trm)
            issues.append(f"{path.name}: unexpected TRM {trm}.")
        observed_rows += len(frame)
        dates = pd.to_datetime(frame["date"], errors="coerce")
        years_present = sorted({int(year) for year in dates.dt.year.dropna().unique()})
        absent = [year for year in years_needed if year not in years_present]
        if absent:
            missing_years[trm] = absent
            issues.append(f"{trm}: missing years {absent} (not filled).")
        file_report = validate_daymet_frame(
            frame,
            years=years_present or years_needed,
            variables=variables,
            require_complete_calendar=True,
        )
        if file_report.issues:
            issues.extend(f"{trm}: {item}" for item in file_report.issues)
        for year in years_present:
            expected_year = expected_daymet_dates_for_years([year])
            observed_year = pd.DatetimeIndex(dates[dates.dt.year == year].dropna().unique()).normalize()
            if len(observed_year) != len(expected_year) or expected_year.difference(observed_year).size:
                incomplete_years.setdefault(trm, []).append(year)

    missing_trms = sorted(expected_set - found)
    if missing_trms:
        issues.append(f"{len(missing_trms)} approved townships have no extract (not filled).")
    unexpected = sorted(set(unexpected))
    invalid_format = sorted(set(invalid_format))

    manifest_file = Path(manifest_path) if manifest_path is not None else source.parent / "manifest.csv"
    if manifest_file.exists():
        manifest = pd.read_csv(manifest_file, dtype={"TRM": "string"})
        if "TRM" in manifest.columns:
            manifest["TRM"] = pad_ats_trm(manifest["TRM"])
            manifest_ids = set(manifest["TRM"].dropna().astype(str))
            extra_manifest = sorted(manifest_ids - expected_set)
            missing_manifest = sorted(found - manifest_ids)
            if extra_manifest:
                msg = f"Manifest lists unexpected TRMs: {extra_manifest}"
                manifest_issues.append(msg)
                issues.append(msg)
            if missing_manifest:
                msg = f"Extracts missing from manifest: {missing_manifest}"
                manifest_issues.append(msg)
                issues.append(msg)
            by_trm = manifest.drop_duplicates("TRM").set_index("TRM")
            for trm in sorted(found & manifest_ids):
                csv_path = source / f"{trm}.csv"
                if not csv_path.exists():
                    continue
                extract = pd.read_csv(csv_path, dtype={"TRM": "string"}, parse_dates=["date"])
                extract["TRM"] = pad_ats_trm(extract["TRM"])
                actual_years = sorted(
                    {int(year) for year in pd.to_datetime(extract["date"]).dt.year.dropna().unique()}
                )
                claimed = _parse_year_list(by_trm.loc[trm, "successful_years"]) if "successful_years" in by_trm.columns else []
                if claimed and claimed != actual_years:
                    msg = (
                        f"Manifest successful_years for {trm}={claimed} "
                        f"but extract has {actual_years}"
                    )
                    manifest_issues.append(msg)
                    issues.append(msg)
                if "n_days" in by_trm.columns:
                    claimed_days = by_trm.loc[trm, "n_days"]
                    if pd.notna(claimed_days) and int(claimed_days) != len(extract):
                        msg = (
                            f"Manifest n_days for {trm}={int(claimed_days)} "
                            f"but extract has {len(extract)} rows"
                        )
                        manifest_issues.append(msg)
                        issues.append(msg)
        else:
            manifest_issues.append("Manifest has no TRM column.")
            issues.append("Manifest has no TRM column.")
    else:
        manifest_issues.append(f"Manifest not found: {manifest_file}")
        issues.append(f"Manifest not found: {manifest_file}")

    complete = not (
        missing_trms
        or unexpected
        or invalid_format
        or mismatches
        or missing_years
        or incomplete_years
        or manifest_issues
        or any("duplicate" in item.lower() for item in issues)
    )
    if complete and observed_rows != expected_rows:
        issues.append(
            f"Observed {observed_rows} rows but expected {expected_rows} "
            f"({len(expected)} townships × {len(years_needed)} years × 365 days)."
        )
        complete = False

    return StudyAreaExtractReport(
        complete=complete,
        expected_townships=len(expected),
        found_townships=len(found),
        expected_years=years_needed,
        expected_rows=expected_rows,
        observed_rows=observed_rows,
        missing_trms=missing_trms,
        unexpected_trms=unexpected,
        invalid_trm_format=invalid_format,
        file_trm_mismatches=mismatches,
        missing_years=missing_years,
        incomplete_years=incomplete_years,
        manifest_issues=manifest_issues,
        issues=issues,
    )


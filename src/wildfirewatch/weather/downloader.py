from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from wildfirewatch.utils.identifiers import pad_ats_trm
from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import data_config, project_config, resolve_path, to_project_relative
from wildfirewatch.weather.daymet_client import (
    DAYMET_V4R1_CATALOG_END_YEAR,
    DAYMET_V4R1_START_YEAR,
    fetch_daymet_pixel,
    parse_daymet_csv,
)
from wildfirewatch.weather.validation import validate_daymet_frame

logger = get_logger(__name__)

MANIFEST_COLUMNS = [
    "TRM",
    "latitude",
    "longitude",
    "requested_year_start",
    "requested_year_end",
    "successful_years",
    "n_days",
    "status",
    "error",
    "attempts",
    "http_status",
    "raw_path",
    "extract_path",
    "downloaded_at",
]


def weather_root(root: Path | None = None) -> Path:
    path = Path(root) if root is not None else resolve_path(project_config()["paths"]["raw_weather"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def _resolved_root(root: Path | None = None) -> Path:
    path = Path(root) if root is not None else weather_root()
    path.mkdir(parents=True, exist_ok=True)
    return path


def raw_response_dir(root: Path | None = None) -> Path:
    path = _resolved_root(root) / "raw_responses"
    path.mkdir(parents=True, exist_ok=True)
    return path


def extract_dir(root: Path | None = None) -> Path:
    path = _resolved_root(root) / "extracts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def manifest_path(root: Path | None = None) -> Path:
    return _resolved_root(root) / "manifest.csv"


def load_manifest(path: Path | None = None, root: Path | None = None) -> pd.DataFrame:
    path = path or manifest_path(root)
    if not path.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    frame = pd.read_csv(path, dtype={"TRM": "string"})
    frame["TRM"] = pad_ats_trm(frame["TRM"])
    return frame


def save_manifest(frame: pd.DataFrame, path: Path | None = None, root: Path | None = None) -> Path:
    path = path or manifest_path(root)
    ordered = frame.reindex(columns=MANIFEST_COLUMNS).copy()
    if "TRM" in ordered.columns:
        ordered["TRM"] = pad_ats_trm(ordered["TRM"])
    extra = _resolved_root(root)
    for column in ("raw_path", "extract_path"):
        if column in ordered.columns:
            ordered[column] = ordered[column].map(
                lambda value: _relativize_manifest_paths(value, extra)
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.partial")
    ordered.to_csv(tmp, index=False)
    tmp.replace(path)
    return path


def _relativize_manifest_paths(value, extra_root: Path) -> str:
    if pd.isna(value) or not str(value).strip():
        return value
    parts = [part.strip() for part in str(value).replace("\\", "/").split(";") if part.strip()]
    relativized = []
    for part in parts:
        path = Path(part)
        if path.is_absolute():
            relativized.append(to_project_relative(path, extra_root=extra_root))
        else:
            relativized.append(part)
    return ";".join(relativized)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _successful_years(frame: pd.DataFrame) -> list[int]:
    years = sorted(int(year) for year in frame["year"].dropna().unique())
    return years


def _cleanup_partials(trm: str, root: Path | None = None) -> None:
    for directory in (raw_response_dir(root), extract_dir(root)):
        for leftover in directory.glob(f"{trm}*.partial"):
            leftover.unlink(missing_ok=True)


def download_one_township(
    trm: str,
    latitude: float,
    longitude: float,
    *,
    start_year: int,
    end_year: int,
    variables: list[str],
    timeout: int,
    max_retries: int,
    backoff_seconds: float,
    session: requests.Session | None = None,
    sleep_fn=None,
    force: bool = False,
    existing: pd.Series | None = None,
    root: Path | None = None,
    years: list[int] | None = None,
) -> dict:
    """Download and validate one centroid. Safe to resume after interruption."""
    trm = str(pad_ats_trm(pd.Series([trm])).iloc[0])
    root_path = _resolved_root(root)
    raw_dir = raw_response_dir(root_path)
    extracts = extract_dir(root_path)
    extract_path = extracts / f"{trm}.csv"
    extract_rel = to_project_relative(extract_path, extra_root=root_path)
    requested_years = (
        sorted({int(year) for year in years})
        if years is not None
        else list(range(int(start_year), int(end_year) + 1))
    )
    fetch_by_year = years is not None
    classic_raw = raw_dir / f"{trm}.txt"
    year_raw_paths = [raw_dir / f"{trm}_{year}.txt" for year in requested_years]
    _cleanup_partials(trm, root_path)

    raw_complete = (
        all(path.exists() for path in year_raw_paths) if fetch_by_year else classic_raw.exists()
    )
    if (
        not force
        and existing is not None
        and existing.get("status") == "success"
        and raw_complete
        and extract_path.exists()
    ):
        logger.info("Skipping TRM=%s; manifest already success", trm)
        row = existing.to_dict()
        row["TRM"] = trm
        row["status"] = "success"
        row["error"] = existing.get("error", "") or ""
        row["extract_path"] = extract_rel
        return row

    now = datetime.now(timezone.utc).isoformat()
    frames: list[pd.DataFrame] = []
    year_http: list[str] = []
    year_errors: list[str] = []
    raw_rels: list[str] = []
    attempts_total = 0
    last_status = 0
    last_parsed = None
    last_raw_rel = to_project_relative(classic_raw, extra_root=root_path)

    fetch_windows = (
        [(year, year) for year in requested_years]
        if fetch_by_year
        else [(int(start_year), int(end_year))]
    )
    for window_start, window_end in fetch_windows:
        result = fetch_daymet_pixel(
            latitude=latitude,
            longitude=longitude,
            start_year=window_start,
            end_year=window_end,
            variables=variables,
            timeout=timeout,
            max_retries=max_retries,
            backoff_seconds=backoff_seconds,
            session=session,
            sleep_fn=sleep_fn,
        )
        attempts_total += int(result.attempts)
        last_status = int(result.status_code)
        label = str(window_start) if window_start == window_end else f"{window_start}-{window_end}"
        year_http.append(f"{label}:{result.status_code}")
        dest_raw = classic_raw if not fetch_by_year else raw_dir / f"{trm}_{window_start}.txt"
        dest_rel = to_project_relative(dest_raw, extra_root=root_path)
        last_raw_rel = dest_rel
        if result.error or result.parsed is None:
            year_errors.append(f"{label}: {result.error or 'parse failed'}")
            continue
        _atomic_write_text(dest_raw, result.raw_text)
        raw_rels.append(dest_rel)
        frames.append(result.parsed.frame)
        last_parsed = result.parsed

    base = {
        "TRM": trm,
        "latitude": latitude,
        "longitude": longitude,
        "requested_year_start": requested_years[0] if requested_years else start_year,
        "requested_year_end": requested_years[-1] if requested_years else end_year,
        "successful_years": "",
        "n_days": 0,
        "attempts": attempts_total,
        "http_status": last_status if not fetch_by_year else ";".join(year_http),
        "raw_path": ";".join(raw_rels) if raw_rels else last_raw_rel,
        "extract_path": extract_rel,
        "downloaded_at": now,
    }
    if not frames or last_parsed is None:
        logger.error("Daymet failed TRM=%s: %s", trm, year_errors)
        return {**base, "status": "failed", "error": "; ".join(year_errors) or "parse failed"}

    daily = pd.concat(frames, ignore_index=True)
    report = validate_daymet_frame(
        daily,
        years=requested_years,
        variables=variables,
        require_complete_calendar=True,
    )
    if year_errors:
        report.issues.extend(year_errors)
    daily = daily.copy()
    daily.insert(0, "TRM", pd.Series([trm] * len(daily), dtype="string"))
    meta_path = extracts / f"{trm}.metadata.json"
    _atomic_write_text(
        meta_path,
        json.dumps(
            {
                "TRM": trm,
                "requested_latitude": latitude,
                "requested_longitude": longitude,
                "requested_years": requested_years,
                "year_http_status": year_http,
                "failed_years": year_errors,
                "extraction": "nearest_1km_daymet_grid_cell",
                "not_a_township_average": True,
                "daymet_software_version": last_parsed.provenance.get("daymet_software_version"),
                "dataset_release": last_parsed.provenance.get("dataset_release"),
                "dataset_doi": last_parsed.provenance.get("dataset_doi"),
                "dataset_citation": last_parsed.provenance.get("dataset_citation"),
                "header_lines": last_parsed.header_lines,
                "metadata": last_parsed.metadata,
                "validation_issues": report.issues,
            },
            indent=2,
        ),
    )
    tmp_csv = extract_path.with_name(extract_path.name + ".partial")
    daily.to_csv(tmp_csv, index=False)
    tmp_csv.replace(extract_path)

    observed_years = _successful_years(daily)
    status = "success" if report.ok and not year_errors else "partial"
    error = "; ".join(report.issues)
    if status == "success":
        logger.info("Daymet success TRM=%s days=%s years=%s", trm, len(daily), observed_years)
    else:
        logger.warning("Daymet partial TRM=%s issues=%s", trm, report.issues)
    return {
        **base,
        "successful_years": ";".join(str(year) for year in observed_years),
        "n_days": len(daily),
        "status": status,
        "error": error,
    }


def download_study_area_weather(
    townships: pd.DataFrame,
    pause_seconds: float | None = None,
    *,
    start_year: int | None = None,
    end_year: int | None = None,
    years: list[int] | None = None,
    output_root: Path | None = None,
    limit: int | None = None,
    force: bool = False,
    session: requests.Session | None = None,
    sleep_fn=None,
) -> pd.DataFrame:
    """Download nearest-grid-cell Daymet extracts for township centroids.

    Does not finalize a study area. Pass an explicit township table.
    """
    cfg = data_config()["weather"]
    requested_years = sorted({int(year) for year in years}) if years is not None else None
    start_year = int(
        min(requested_years)
        if requested_years
        else (start_year if start_year is not None else cfg["year_start"])
    )
    end_year = int(
        max(requested_years)
        if requested_years
        else (end_year if end_year is not None else cfg["year_end"])
    )
    if end_year > DAYMET_V4R1_CATALOG_END_YEAR:
        logger.warning(
            "Requested year_end=%s is after catalog end year %s",
            end_year,
            DAYMET_V4R1_CATALOG_END_YEAR,
        )
    if start_year < DAYMET_V4R1_START_YEAR:
        raise ValueError(f"Daymet North America starts in {DAYMET_V4R1_START_YEAR}")

    pause = pause_seconds if pause_seconds is not None else float(cfg["request_pause_seconds"])
    timeout = int(cfg.get("timeout_seconds", 120))
    max_retries = int(cfg.get("max_retries", 5))
    backoff = float(cfg.get("backoff_seconds", 1.0))
    variables = list(cfg["variables"])
    root = _resolved_root(output_root)

    required = {"TRM", "latitude", "longitude"}
    missing = required.difference(townships.columns)
    if missing:
        raise ValueError(f"Township table missing {missing}")

    frame = townships.copy()
    frame["TRM"] = pad_ats_trm(frame["TRM"])
    frame = frame.dropna(subset=["TRM", "latitude", "longitude"])
    frame = frame.drop_duplicates(subset=["TRM"], keep="first")
    if limit is not None:
        frame = frame.head(int(limit))

    manifest = load_manifest(root=root)
    by_trm = manifest.set_index("TRM") if len(manifest) else pd.DataFrame()
    rows: list[dict] = []
    owned_session = session is None
    session = session or requests.Session()
    try:
        for index, row in enumerate(frame.itertuples(index=False), start=1):
            existing = by_trm.loc[row.TRM] if len(by_trm) and row.TRM in by_trm.index else None
            if isinstance(existing, pd.DataFrame):
                existing = existing.iloc[-1]
            logger.info(
                "Daymet %s/%s TRM=%s lon=%s lat=%s years=%s",
                index,
                len(frame),
                row.TRM,
                row.longitude,
                row.latitude,
                requested_years or f"{start_year}-{end_year}",
            )
            record = download_one_township(
                str(row.TRM),
                float(row.latitude),
                float(row.longitude),
                start_year=start_year,
                end_year=end_year,
                years=requested_years,
                variables=variables,
                timeout=timeout,
                max_retries=max_retries,
                backoff_seconds=backoff,
                session=session,
                sleep_fn=sleep_fn,
                force=force,
                existing=existing,
                root=root,
            )
            rows.append(record)
            updated = pd.DataFrame(rows)
            merged = _upsert_manifest(manifest, updated)
            save_manifest(merged, root=root)
            if sleep_fn is None:
                import time

                time.sleep(pause)
            else:
                sleep_fn(pause)
    finally:
        if owned_session:
            session.close()
    return _upsert_manifest(manifest, pd.DataFrame(rows))


def _upsert_manifest(existing: pd.DataFrame, updates: pd.DataFrame) -> pd.DataFrame:
    if updates.empty:
        return existing
    if "TRM" in updates.columns:
        keep = existing[~existing["TRM"].isin(updates["TRM"])] if len(existing) else existing
        combined = pd.concat([keep, updates], ignore_index=True)
        return combined.reindex(columns=MANIFEST_COLUMNS)
    raise ValueError("Manifest updates must include TRM.")


def rewrite_manifest_relative_paths() -> pd.DataFrame:
    """Rewrite existing manifest path columns to project-relative POSIX paths."""
    frame = load_manifest()
    if frame.empty:
        return frame
    save_manifest(frame)
    return load_manifest()


def refresh_extract_metadata() -> list[Path]:
    """Refresh sidecar JSON from raw NASA headers without rewriting observations."""
    updated: list[Path] = []
    for raw in sorted(raw_response_dir().glob("*.txt")):
        parsed = parse_daymet_csv(raw.read_text(encoding="utf-8"))
        meta_path = extract_dir() / f"{raw.stem}.metadata.json"
        existing = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        existing["TRM"] = raw.stem
        existing["daymet_software_version"] = parsed.provenance.get("daymet_software_version")
        existing["dataset_release"] = parsed.provenance.get("dataset_release")
        existing["dataset_doi"] = parsed.provenance.get("dataset_doi")
        existing["dataset_citation"] = parsed.provenance.get("dataset_citation")
        existing["header_lines"] = parsed.header_lines
        existing["metadata"] = parsed.metadata
        _atomic_write_text(meta_path, json.dumps(existing, indent=2))
        updated.append(meta_path)
        logger.info(
            "Metadata TRM=%s software=%s dataset=%s doi=%s",
            raw.stem,
            existing["daymet_software_version"],
            existing["dataset_release"],
            existing["dataset_doi"],
        )
    return updated

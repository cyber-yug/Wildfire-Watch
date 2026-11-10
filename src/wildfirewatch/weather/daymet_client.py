from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from io import StringIO

import pandas as pd
import requests

DAYMET_URL = "https://daymet.ornl.gov/single-pixel/api/data"
DEFAULT_VARIABLES = ["tmin", "tmax", "prcp", "vp", "srad", "swe"]
VARIABLE_ALIASES = {
    "tmax": "tmax",
    "tmin": "tmin",
    "prcp": "prcp",
    "srad": "srad",
    "vp": "vp",
    "swe": "swe",
    "dayl": "dayl",
}

# NASA Earthdata catalog for Daymet Daily V4 R1 (DOI 10.3334/ORNLDAAC/2129,
# dataset version 4.1) lists temporal extent 1950-01-01 to 2025-12-31.
# Continental North America itself starts in 1980. Original Daymet V4
# (DOI 10.3334/ORNLDAAC/1840) ended in 2021; V4 R1 is the current product
# and is updated after each complete calendar year.
DAYMET_V4R1_START_YEAR = 1980
DAYMET_V4R1_CATALOG_END_YEAR = 2025
DAYMET_V4R1_EVIDENCE = (
    "https://www.earthdata.nasa.gov/data/catalog/ornl-cloud-daymet-daily-v4r1-2129-4.1"
)


DAYMET_SOFTWARE_RE = re.compile(r"Daymet Software Version\s+([0-9.]+)", re.I)
DAYMET_DOI_RE = re.compile(r"10\.\d{4,}/[^\s;,]+")
DAYMET_DATASET_RE = re.compile(r"Version 4 R1", re.I)


def parse_daymet_provenance(header_lines: list[str]) -> dict[str, str | None]:
    """Separate extraction-software version from the V4 R1 dataset citation.

    The Single Pixel header reports ``Daymet Software Version 4.0`` and a
    citation to dataset **Version 4 R1** (DOI 10.3334/ORNLDAAC/2129). Those
    are not the same identifier.
    """
    blob = "\n".join(header_lines)
    software = None
    match = DAYMET_SOFTWARE_RE.search(blob)
    if match:
        software = match.group(1)
    doi = None
    doi_match = DAYMET_DOI_RE.search(blob)
    if doi_match:
        doi = doi_match.group(0).rstrip(".;")
    citation = None
    for line in header_lines:
        if "how to cite" in line.lower() or "doi.org" in line.lower() or "ORNL DAAC" in line:
            citation = line.split(":", 1)[-1].strip() if ":" in line else line.strip()
            break
    dataset_release = "Version 4 R1" if DAYMET_DATASET_RE.search(blob) else None
    return {
        "daymet_software_version": software,
        "dataset_release": dataset_release,
        "dataset_doi": doi,
        "dataset_citation": citation,
    }


@dataclass
class DaymetParseResult:
    metadata: dict[str, str]
    frame: pd.DataFrame
    header_lines: list[str]
    provenance: dict[str, str | None]


@dataclass
class DaymetFetchResult:
    raw_text: str
    status_code: int
    parsed: DaymetParseResult | None = None
    attempts: int = 1
    error: str | None = None
    params: dict[str, str] = field(default_factory=dict)


def daymet_dates_for_year(year: int) -> pd.DatetimeIndex:
    """Dates present in one Daymet year (always 365 days).

    Leap years include 29 February and omit 31 December.
    """
    start = pd.Timestamp(year=year, month=1, day=1)
    end = pd.Timestamp(year=year, month=12, day=30 if calendar.isleap(year) else 31)
    return pd.date_range(start, end, freq="D")


def expected_daymet_dates_for_years(years: list[int] | tuple[int, ...]) -> pd.DatetimeIndex:
    ordered = sorted({int(year) for year in years})
    if not ordered:
        return pd.DatetimeIndex([])
    parts = [daymet_dates_for_year(year) for year in ordered]
    return parts[0].append(parts[1:]) if len(parts) > 1 else parts[0]


def expected_daymet_dates(start_year: int, end_year: int) -> pd.DatetimeIndex:
    return expected_daymet_dates_for_years(range(start_year, end_year + 1))


def _normalize_column(name: str) -> str:
    base = name.strip().lower().split("(")[0].strip().replace(" ", "_")
    return VARIABLE_ALIASES.get(base, base)


def parse_daymet_csv(text: str) -> DaymetParseResult:
    """Parse a Single Pixel Extraction CSV, keeping metadata headers.

    Official format: several metadata lines, then a ``year,yday,...`` header
    and one row per Daymet day (365 days per year).
    """
    if not text or not text.strip():
        raise ValueError("Daymet response is empty.")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    header_idx = None
    for index, line in enumerate(lines):
        stripped = line.lstrip("#").strip().lower()
        if stripped.startswith("year") and "yday" in stripped:
            header_idx = index
            break
    if header_idx is None:
        raise ValueError("Daymet CSV is missing a year/yday header row.")

    header_lines = [line for line in lines[:header_idx] if line.strip()]
    metadata: dict[str, str] = {}
    for line in header_lines:
        cleaned = line.lstrip("#").strip()
        if ":" in cleaned:
            key, value = cleaned.split(":", 1)
            metadata[key.strip()] = value.strip()
        elif "=" in cleaned:
            key, value = cleaned.split("=", 1)
            metadata[key.strip()] = value.strip()

    table_text = "\n".join(line for line in lines[header_idx:] if line.strip())
    frame = pd.read_csv(StringIO(table_text))
    frame.columns = [_normalize_column(str(col)) for col in frame.columns]
    if "year" not in frame.columns or "yday" not in frame.columns:
        raise ValueError(f"Parsed Daymet columns missing year/yday: {list(frame.columns)}")
    frame["year"] = pd.to_numeric(frame["year"], errors="coerce").astype("Int64")
    frame["yday"] = pd.to_numeric(frame["yday"], errors="coerce").astype("Int64")
    invalid_calendar = frame["year"].isna() | frame["yday"].isna()
    if invalid_calendar.any():
        raise ValueError("Daymet rows have invalid year or yday values.")
    if (frame["yday"] < 1).any() or (frame["yday"] > 365).any():
        raise ValueError("Daymet yday values must be in 1..365.")
    frame["date"] = pd.to_datetime(
        frame["year"].astype(int).astype(str) + frame["yday"].astype(int).astype(str).str.zfill(3),
        format="%Y%j",
        errors="coerce",
    )
    if frame["date"].isna().any():
        raise ValueError("Some Daymet year/yday pairs could not be converted to dates.")
    for column in DEFAULT_VARIABLES:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    provenance = parse_daymet_provenance(header_lines)
    return DaymetParseResult(
        metadata=metadata,
        frame=frame,
        header_lines=header_lines,
        provenance=provenance,
    )


def request_with_retry(
    session: requests.Session,
    params: dict[str, str],
    *,
    timeout: int = 120,
    max_retries: int = 5,
    backoff_seconds: float = 1.0,
    sleep_fn=None,
) -> requests.Response:
    """GET with exponential backoff on timeouts, connection errors, and 429/5xx."""
    import time

    sleep_fn = time.sleep if sleep_fn is None else sleep_fn
    last_error: Exception | None = None
    retry_statuses = {429, 500, 502, 503, 504}
    for attempt in range(1, max_retries + 1):
        try:
            response = session.get(DAYMET_URL, params=params, timeout=timeout)
            if response.status_code in retry_statuses:
                last_error = requests.HTTPError(
                    f"HTTP {response.status_code} for Daymet request",
                    response=response,
                )
            else:
                response.raise_for_status()
                response._wildfirewatch_attempts = attempt  # type: ignore[attr-defined]
                return response
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
            last_error = exc
        if attempt < max_retries:
            retry_after = None
            if isinstance(last_error, requests.HTTPError) and last_error.response is not None:
                retry_after = last_error.response.headers.get("Retry-After")
            delay = float(retry_after) if retry_after and str(retry_after).isdigit() else (
                backoff_seconds * (2 ** (attempt - 1))
            )
            sleep_fn(delay)
    assert last_error is not None
    raise last_error


def fetch_daymet_pixel(
    latitude: float,
    longitude: float,
    start_year: int,
    end_year: int,
    variables: list[str] | None = None,
    timeout: int = 120,
    max_retries: int = 5,
    backoff_seconds: float = 1.0,
    session: requests.Session | None = None,
    sleep_fn=None,
) -> DaymetFetchResult:
    """Download nearest 1 km Daymet grid cell for a lat/lon.

    This is not a township spatial average. The Single Pixel tool maps the
    requested coordinate to the nearest Daymet land cell.
    """
    variables = variables or list(DEFAULT_VARIABLES)
    params = {
        "lat": f"{latitude:.6f}",
        "lon": f"{longitude:.6f}",
        "vars": ",".join(variables),
        "start": f"{start_year}-01-01",
        "end": f"{end_year}-12-31",
        "format": "csv",
    }
    owned_session = session is None
    session = session or requests.Session()
    try:
        response = request_with_retry(
            session,
            params,
            timeout=timeout,
            max_retries=max_retries,
            backoff_seconds=backoff_seconds,
            sleep_fn=sleep_fn,
        )
        raw_text = response.text
        attempts = getattr(response, "_wildfirewatch_attempts", 1)
        parsed = parse_daymet_csv(raw_text)
        return DaymetFetchResult(
            raw_text=raw_text,
            status_code=response.status_code,
            parsed=parsed,
            attempts=attempts,
            params=params,
        )
    except Exception as exc:
        return DaymetFetchResult(
            raw_text="",
            status_code=getattr(getattr(exc, "response", None), "status_code", 0) or 0,
            error=str(exc),
            params=params,
        )
    finally:
        if owned_session:
            session.close()

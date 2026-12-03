# Daymet weather extraction

## What is extracted

WildfireWatch requests NASA Daymet daily weather at each Alberta township
**centroid**. The Single Pixel Extraction Tool maps that longitude/latitude to
the **nearest 1 km × 1 km Daymet land grid cell**.

This is **not** a spatial average over the township polygon. Townships that
span multiple kilometres can contain weather variation that a single cell
cannot represent.

Variables (no incident-time fire-weather fields):

- `tmin`, `tmax` (°C)
- `prcp` (mm/day)
- `vp` (Pa)
- `srad` (W/m²)
- `swe` (kg/m²)

## Year availability (verified 2026-11-06)

| Product | DOI / catalog | Temporal coverage |
| --- | --- | --- |
| Daymet V4 (superseded daily product) | [10.3334/ORNLDAAC/1840](https://daac.ornl.gov/cgi-bin/dsviewer.pl?ds_id=1840) | Continental NA **1980–2021** |
| Daymet V4 R1 (current) | [10.3334/ORNLDAAC/2129](https://www.earthdata.nasa.gov/data/catalog/ornl-cloud-daymet-daily-v4r1-2129-4.1) | Catalog temporal extent **1950-01-01 to 2025-12-31**; continental NA starts **1980** |

NASA Earthdata describes V4 R1 as running through **December 31 of the most
recent full calendar year**. As of this audit (November 2026), **2025** is the
latest complete year. The downloader records **successful years from the
parsed response**. Incomplete years are reported and are never treated as
complete. Missing days are **not** interpolated or filled.

## Calendar

Every Daymet year has **365** days ([SPET guide](https://daymet.ornl.gov/single-pixel-tool-guide)):

- Non-leap years: 1 January–31 December
- Leap years: include 29 February; **omit 31 December** (`yday` 365 = 30 December)

Keep the dates returned by the API. Do not invent 31 December rows for leap
years and do not shift dates onto a 366-day Gregorian calendar.

The header line ``Daymet Software Version 4.0`` is the **extraction
software**. The citation ``Daymet ... Version 4 R1`` with DOI
``10.3334/ORNLDAAC/2129`` is the **dataset release**. Do not treat 4.0 as
V4 R1.

## `--input` schema

Required columns:

- `TRM` (six-character ATS identifier; read as string)
- `latitude`
- `longitude`

Additional columns are ignored. Coordinates must come from
`data/raw/spatial/alberta_township_centroids.csv`.

`--year-start` / `--year-end` without `--years` issues **one HTTP request per
township** for that inclusive range. `--years 2006,2008,2025` issues one
request per listed year and does not download the years in between.

`--output-root` writes `raw_responses/`, `extracts/`, and `manifest.csv` under
that directory. It does not reuse another pilot folder.

## Output locations

```
data/raw/weather/daymet/                         # original 2006 technical pilot
  raw_responses/{TRM}.txt
  extracts/{TRM}.csv
  manifest.csv
data/raw/weather/daymet/study_area_pilot/        # 3-township year probe
data/raw/weather/daymet/study_area_full/         # dedicated full 76-township extract
  raw_responses/{TRM}.txt
  extracts/{TRM}.csv
  extracts/{TRM}.metadata.json
  manifest.csv
data/processed/weather/
  township_daily_weather.parquet                 # technical-pilot default
  study_area_pilot_township_daily_weather.parquet
  study_area_full_township_daily_weather.parquet
  study_area_full_township_daily_weather.completeness.json
```

If every approved township has all 20 years (2006–2025) at 365 Daymet days
each, the full panel has **76 × 20 × 365 = 554,800** rows. A completeness
sidecar records missing townships or years instead of filling them.

## Commands

Technical 2006 pilot (already run; do not overwrite):

```bash
python scripts/05_download_weather.py --pilot --limit 3 --year-start 2006 --year-end 2006
```

Study-area year probe (already run; do not overwrite):

```bash
python scripts/05_download_weather.py --input data/interim/daymet_study_area_pilot_input.csv --years 2006,2008,2025 --output-root data/raw/weather/daymet/study_area_pilot
```

Full 76-township extraction (prepared; **do not run until explicitly approved**).
Input: `data/interim/daymet_study_area_full_input.csv` (76 TRMs, official centroids).
One request per township for 2006–2025, dedicated output root:

```bash
python scripts/05_download_weather.py --input data/interim/daymet_study_area_full_input.csv --year-start 2006 --year-end 2025 --output-root data/raw/weather/daymet/study_area_full
```

Process the dedicated full-extraction directory (does not read the technical
pilot or the three-township probe):

```bash
python scripts/06_process_weather.py --input-root data/raw/weather/daymet/study_area_full --output data/processed/weather/study_area_full_township_daily_weather.parquet --expected-townships data/processed/spatial/final_study_area_townships.csv --year-start 2006 --year-end 2025
```

If some township-years are still missing, add `--allow-incomplete` for a
diagnostic Parquet. The completeness JSON will still set `"complete": false`.
An explicit `--input-root` that does not exist is an error; script 06 does not
fall back to `data/raw/weather/daymet/extracts`.

Default processing (backward compatible; technical-pilot extracts only):

```bash
python scripts/06_process_weather.py
```

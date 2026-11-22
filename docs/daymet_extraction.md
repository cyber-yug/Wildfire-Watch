# Daymet weather extraction

## What we extract

We request NASA Daymet daily weather at the centroid of each Alberta township.
The Single Pixel Extraction Tool maps that longitude/latitude to the nearest
1 km × 1 km Daymet land grid cell.

This is a single grid cell, not an average over the township polygon. A
township covers several kilometres, so some local weather variation is lost.

Variables (no incident-time fire-weather fields):

- `tmin`, `tmax` (°C)
- `prcp` (mm/day)
- `vp` (Pa)
- `srad` (W/m²)
- `swe` (kg/m²)

## Year availability (checked 2026-11-06)

| Product | DOI / catalog | Temporal coverage |
| --- | --- | --- |
| Daymet V4 (superseded daily product) | [10.3334/ORNLDAAC/1840](https://daac.ornl.gov/cgi-bin/dsviewer.pl?ds_id=1840) | Continental NA 1980–2021 |
| Daymet V4 R1 (current) | [10.3334/ORNLDAAC/2129](https://www.earthdata.nasa.gov/data/catalog/ornl-cloud-daymet-daily-v4r1-2129-4.1) | Catalog temporal extent 1950-01-01 to 2025-12-31; continental NA starts in 1980 |

According to NASA Earthdata, V4 R1 runs through 31 December of the most recent
full calendar year, which in November 2026 is 2025. The downloader logs the
years that were actually returned in the response. Incomplete years are
reported as incomplete, and missing days are left missing (no interpolation or
filling).

## Calendar

Every Daymet year has 365 days ([SPET guide](https://daymet.ornl.gov/single-pixel-tool-guide)):

- Non-leap years: 1 January–31 December
- Leap years: 29 February is included and 31 December is dropped (`yday` 365 = 30 December)

We keep the dates exactly as the API returns them. We don't add 31 December
rows for leap years or shift dates onto a 366-day calendar.

The header line ``Daymet Software Version 4.0`` refers to the extraction
software. The citation ``Daymet ... Version 4 R1`` with DOI
``10.3334/ORNLDAAC/2129`` is the dataset release. The two version numbers are
unrelated, so "4.0" does not mean V4 R1.

## `--input` schema

Required columns:

- `TRM` (six-character ATS identifier, read as a string)
- `latitude`
- `longitude`

Any other columns are ignored. Coordinates should come from
`data/raw/spatial/alberta_township_centroids.csv`.

Using `--year-start` / `--year-end` without `--years` sends one HTTP request
per township covering the whole inclusive range. `--years 2006,2008,2025` sends
one request per listed year and skips the years in between.

`--output-root` writes `raw_responses/`, `extracts/`, and `manifest.csv` into
that directory, so each run gets its own folder.

## Output locations

```
data/raw/weather/daymet/                         # original 2006 technical pilot
  raw_responses/{TRM}.txt
  extracts/{TRM}.csv
  manifest.csv
data/raw/weather/daymet/study_area_pilot/        # 3-township year probe
data/raw/weather/daymet/study_area_full/         # full 76-township extract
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

With all 20 years (2006–2025) at 365 Daymet days for each approved township,
the full panel has 76 × 20 × 365 = 554,800 rows. Any missing townships or years
are recorded in the completeness sidecar rather than filled in.

## Commands

Technical 2006 pilot (already done; keep the existing output):

```bash
python scripts/05_download_weather.py --pilot --limit 3 --year-start 2006 --year-end 2006
```

Study-area year probe (already done; keep the existing output):

```bash
python scripts/05_download_weather.py --input data/interim/daymet_study_area_pilot_input.csv --years 2006,2008,2025 --output-root data/raw/weather/daymet/study_area_pilot
```

Full 76-township extraction. The input is
`data/interim/daymet_study_area_full_input.csv` (76 TRMs with official
centroids), with one request per township for 2006–2025 and its own output
folder. This has already been run and its output is in the shared data release,
so only re-run it if the team agrees to refresh the weather data:

```bash
python scripts/05_download_weather.py --input data/interim/daymet_study_area_full_input.csv --year-start 2006 --year-end 2025 --output-root data/raw/weather/daymet/study_area_full
```

Processing the full extraction folder (this does not read the technical pilot
or the three-township probe):

```bash
python scripts/06_process_weather.py --input-root data/raw/weather/daymet/study_area_full --output data/processed/weather/study_area_full_township_daily_weather.parquet --expected-townships data/processed/spatial/final_study_area_townships.csv --year-start 2006 --year-end 2025
```

If some township-years are still missing, `--allow-incomplete` produces a
diagnostic Parquet, but the completeness JSON will still say
`"complete": false`. If the `--input-root` folder doesn't exist, script 06
stops with an error instead of falling back to
`data/raw/weather/daymet/extracts`.

Default processing (technical-pilot extracts only, kept for backward
compatibility):

```bash
python scripts/06_process_weather.py
```

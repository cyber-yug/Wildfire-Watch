# WildfireWatch codebase audit

Date: 2026-11-06  
Prepared by: WildfireWatch project team  
Scope: environment check, methodology alignment, small safe fixes, unit tests.  
Out of scope: Daymet download, final study-area selection, model training.

> Status update: this audit describes the repository as of 2026-11-06. Since
> then the study area has been finalised (`train_mf10_rank1_expanded`), Daymet
> has been downloaded for all 76 townships (2006–2025), and the final
> township-day ML panel has been built and shared. See `docs/study_area.md`,
> `docs/daymet_extraction.md` and `reports/eda_report.md`.

## Existing architecture

The repository is a linear research pipeline built around an importable
package, `wildfirewatch` (`src/` layout).

| Layer | Role |
| --- | --- |
| `config/*.yaml` | Paths, CRS, column maps, Daymet variables, model hyperparameters |
| `src/wildfirewatch/` | Reusable data, spatial, weather, feature, model, and evaluation code |
| `scripts/01`–`09` | Executable pipeline stages |
| `notebooks/01`–`11` | Exploratory counterparts (not re-run for this audit) |
| `data/raw` → `interim` → `processed` | Data products |
| `tests/` | Unit tests with synthetic fixtures |

There are two township downloaders: `download_alberta_townships.py` at the
repo root and `wildfirewatch.spatial.township.download_alberta_townships()`.
Both write the same spatial products. We left both in place.

`pyproject.toml` originally listed no runtime dependencies, so
`pip install -e .` did not install pandas or geopandas. The dependencies are
now listed under `[project].dependencies`.

## Pipeline stages

1. Audit and clean the wildfire CSV (`scripts/01_audit_wildfire_data.py`)
2. Assign fires to ATS polygons (`scripts/02_assign_townships.py`)
3. Geographic summary and maps (`scripts/03_analyze_geography.py`)
4. Study-area diagnostics (`scripts/04_select_study_area.py`); at the time of the audit this did not yet produce a final region
5. Daymet download (`scripts/05_download_weather.py`); not run at the time of the audit
6. Weather concatenation (`scripts/06_process_weather.py`)
7. Township-day dataset (`scripts/07_build_dataset.py`)
8. Train models (`scripts/08_train_models.py`)
9. Evaluate (`scripts/09_evaluate_models.py`)

## Python version

| Item | Value |
| --- | --- |
| Declared (`pyproject.toml`) | `requires-python = ">=3.11"` |
| Preferred for the course | 3.11 or 3.12 |
| Interpreter used for the audit | CPython 3.14.8 (`C:\Python314\python.exe`) |
| Virtualenv | None (no `.venv`); packages were installed on the system 3.14 interpreter |

We stayed on Python 3.14. The core geospatial/ML packages imported and the
tests passed on it, but it is newer than the preferred 3.11/3.12. For a
reproducible course environment, a separate 3.12 venv would be better, kept
apart from the system 3.14 install.

## Dependency check

Commands run:

```text
python --version
python -m pip install -e .
python -m pip install -r requirements.txt
python -c "import wildfirewatch, pandas, numpy, geopandas, shapely, pyarrow, sklearn"
python -m pytest -v
```

Results:

- `pip install -e .` worked (wildfirewatch 0.1.0, editable).
- `pip install -r requirements.txt` worked; every listed package was already installed.
- The core imports worked.

Installed versions on the audit machine:

| Package | Version |
| --- | --- |
| pandas | 3.0.6 |
| numpy | 2.5.3 |
| geopandas | 1.2.0 |
| shapely | 2.2.0 |
| pyarrow | 26.0.0 |
| scikit-learn | 1.9.1 |
| pyyaml | 6.0.3 |
| pytest | 9.2.0 |
| pyogrio | 0.13.0 |
| pyproj | 3.8.0 |

Nothing failed to install. The lower bounds in `requirements.txt` are loose
(`pandas>=2.1` while pandas 3 is installed). That is fine for now, but we
should pin them before the final submission.

## Data availability (at the time of the audit)

| Dataset | Path | Status |
| --- | --- | --- |
| Historical wildfires | `data/raw/wildfire/fp-historical-wildfire-data-2006-2025.csv` | Present; 27,828 rows |
| Township polygons | `data/raw/spatial/alberta_townships.gpkg` / `.geojson` | Present; 7,237 polygons, unique `TRM`, CRS EPSG:4326, 0 invalid geometries |
| Township centroids | `data/raw/spatial/alberta_township_centroids.csv` | Present; 7,237 rows. The CSV had lost leading zeros, so the loader now pads `TRM` to 6 digits and the keys match the polygons. |
| Daymet extracts | `data/raw/weather/daymet/` | Empty (only `.gitkeep`) |
| Data dictionary PDF | listed in the original tree | Not present |

Files produced during the audit:

- `data/interim/wildfire_cleaned.csv`: 27,828 rows; `event_date` taken from `REPORTED_DATE`
- `data/interim/wildfires_with_township_assignment.csv`: 27,825 assigned, 3 unmatched
- `data/interim/unmatched_wildfires.csv`: the 3 unmatched records

Wildfire schema (actual headers): `YEAR`, `FIRE_NUMBER`, `LATITUDE`,
`LONGITUDE`, `REPORTED_DATE`, `DISCOVERED_DATE`, `FIRE_START_DATE`, plus
incident-time weather (`TEMPERATURE`, `RELATIVE_HUMIDITY`, `WIND_SPEED`, …).
The incident fields must not be used as model features.

Date checks on the raw extract:

- `REPORTED_DATE`: 0 missing; range 2006-04-02 to 2025-12-16
- `YEAR != REPORTED_DATE.year`: 355 records (flagged, not dropped)
- `DISCOVERED_DATE` missing: 5,851
- `FIRE_START_DATE` missing: 719

## Spatial checks

Computed after turning off nearest-neighbour snapping:

| Check | Observed | Prior reference |
| --- | --- | --- |
| Township polygons | 7,237 | 7,237 |
| Wildfire records | 27,828 | 27,828 |
| Assigned | 27,825 | 27,825 |
| Unmatched | 3 | 3 |
| Townships with fires | 3,665 | 3,665 |
| Townships without fires | 3,572 | 3,572 |

Unmatched fires (deliberately left unmatched):

| fire_id | latitude | longitude |
| --- | --- | --- |
| 2007-CWF172 | 49.645117 | -114.668200 |
| 2009-LWF134 | 56.045233 | -110.000917 |
| 2009-CWF153 | 50.585333 | -115.076067 |

`2009-LWF134` sits right on the eastern longitude bound (~110°W). All three
should be checked on a map before anyone decides to drop them.

## Bugs found and fixed

1. **Event date.** The code used `DISCOVERED_DATE`, falling back to
   `FIRE_START_DATE`. It now uses `REPORTED_DATE` only.
2. **Same-day target.** Panel date `t` was labelled with fires on day `t`. The
   target is now `reported_next_day`, i.e. a fire reported on `t+1`.
3. **Nearest-township fill.** Unmatched points were assigned to the nearest
   township. This was removed; unmatched rows keep a null `TRM`.
4. **Study area.** The code picked the top 200 townships by fire count. Script
   04 now writes contiguous-cluster diagnostics, and `train_mf10_rank1_expanded`
   is the approved region (`study_area.finalized: true`). See
   `docs/study_area.md`.
5. **Rolling weather.** Rolling windows used `shift(1)`, which left out day
   `t`. With a next-day target, weather at the end of day `t` is allowed, so
   the windows now include `t` and still exclude future days.
6. **Centroid `TRM`.** Leading zeros were lost when pandas read the CSV. The
   loader now reads `TRM` as a string and zero-pads numeric codes to 6 digits.
7. **Dataset builder always wrote**
   `data/processed/modeling/township_day.parquet`, so a unit test could leak
   synthetic rows into the project data. Writing is now opt-in through
   `output_path`.
8. **Config/docs** still described discovery-day ignition. Updated.
9. **`pyproject.toml`** had no runtime dependencies. Fixed.

## Open items at the time of the audit

- Daymet had not been downloaded for the approved 76 townships (only the 2006 pilot, for other TRMs).
- Study region chosen: `train_mf10_rank1_expanded` (76 townships).
- Models had not been trained.
- Notebooks still described the old same-day / discovery-date approach.
- The Daymet V4 R1 catalog covers through 2025, but the local extracts for the study area did not yet.

## Methodology inconsistencies

| Topic | Previous code | Required | Action |
| --- | --- | --- | --- |
| Event date | Discovery/start | `REPORTED_DATE` | Fixed |
| Target | Same-day ignition | `Y(i, t+1)` | Fixed |
| Spatial unmatched | Nearest 2.5 km | Keep unmatched | Fixed |
| Study area | Top 200 by count | Contiguous region + negatives | `train_mf10_rank1_expanded` approved |
| Weather vars | included `dayl`, missing `swe` | tmin, tmax, prcp, vp, srad, swe | Config/client updated; no download |
| Incident weather | not used, but not guarded against | Must not be predictors | Dropped if present; excluded from `feature_columns` |
| Rolling leakage | shifted (conservative) | No future data; cutoff at t | Rolling includes t only |

Questions we left open for the team to decide:

- Whether prediction dates `t` should be limited to the fire season even
  though a `t+1` label can fall on 1 November (the season ends in October).
  The panel currently keeps weather rows for April–October only.
- How to handle the 355 records where `YEAR` and the `REPORTED_DATE` year
  differ (currently kept and flagged).
- (Resolved) The study region is `train_mf10_rank1_expanded` (76 townships,
  including zero-fire neighbours).

## Tests

Command: `python -m pytest -v`

Result: 21 passed, 0 failed.

Tests added or updated:

1. A report on day `t+1` gives target 1 on prediction date `t`
2. A report on day `t` does not label date `t`
3. Several fires in the same township and date give one positive with count > 1
4. Township-days without reports stay 0
5. Rolling weather does not use future observations
6. Missing/invalid `TRM` is excluded from labels; an unmatched spatial join stays NA
7. Duplicate township-date weather rows are collapsed
8. `REPORTED_DATE` is the event date and the configs agree
9. The contiguous-cluster helper is diagnostic only (it includes a neighbour as
   `negative_candidate`)

## Suggested next steps (as of the audit)

1. Map the three unmatched fires.
2. Study region approved (`train_mf10_rank1_expanded`).
3. Download Daymet for the approved 76 townships only, for 2006–2025, once
   the team agrees.
4. Update the notebooks to the next-day / `REPORTED_DATE` methodology.
5. Optionally set up a Python 3.12 virtualenv for the course submission.
6. Decide how to handle the 2024–2025 fire years given Daymet's last complete year.

## Files changed during the audit

The raw wildfire and township files were not overwritten. The interim
assignment files were regenerated so that `event_date` and the handling of
unmatched fires follow the corrected methodology.

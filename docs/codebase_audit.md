# WildfireWatch codebase audit

Date: 2026-11-06  
Auditor: Cursor Grok 4.6  
Scope: environment verification, methodology alignment, safe fixes, unit tests.  
Not in scope: Daymet download, final study-area selection, model training.

## Existing architecture

The repository is a linear research pipeline around an importable package
`wildfirewatch` (`src/` layout).

| Layer | Role |
| --- | --- |
| `config/*.yaml` | Paths, CRS, column maps, Daymet variables, model hyperparameters |
| `src/wildfirewatch/` | Reusable data, spatial, weather, feature, model, and evaluation code |
| `scripts/01`–`09` | Executable pipeline stages |
| `notebooks/01`–`11` | Exploratory counterparts (not re-executed in this audit) |
| `data/raw` → `interim` → `processed` | Data products |
| `tests/` | Unit tests with synthetic fixtures |

Duplicate downloader: `download_alberta_townships.py` at the repo root and
`wildfirewatch.spatial.township.download_alberta_townships()`. Both write the
same spatial products. Left in place; do not delete.

`pyproject.toml` originally declared no runtime dependencies, so
`pip install -e .` did not install pandas/geopandas. Dependencies are now
declared in `[project].dependencies`.

## Existing pipeline stages

1. Audit and clean wildfire CSV (`scripts/01_audit_wildfire_data.py`)
2. Assign fires to ATS polygons (`scripts/02_assign_townships.py`)
3. Geographic summary and maps (`scripts/03_analyze_geography.py`)
4. Study-area **diagnostics** (`scripts/04_select_study_area.py`) — not a final region
5. Daymet download (`scripts/05_download_weather.py`) — **do not run yet**
6. Weather concatenation (`scripts/06_process_weather.py`)
7. Township-day dataset (`scripts/07_build_dataset.py`)
8. Train models (`scripts/08_train_models.py`)
9. Evaluate (`scripts/09_evaluate_models.py`)

## Python version requirements

| Item | Value |
| --- | --- |
| Declared (`pyproject.toml`) | `requires-python = ">=3.11"` |
| Preferred for this course | 3.11 or 3.12 |
| Interpreter used in this audit | **CPython 3.14.8** (`C:\Python314\python.exe`) |
| Virtualenv | None present (no `.venv`). Packages are installed on the system 3.14 interpreter. |

Python 3.14 was **not** switched. Core geospatial/ML packages imported and
tests passed on 3.14. That is newer than the preferred 3.11/3.12 range. For a
reproducible course environment, create a 3.12 venv later; do not mix it with
this system 3.14 install without an explicit decision.

## Dependency verification (actually run)

Commands run:

```text
python --version
python -m pip install -e .
python -m pip install -r requirements.txt
python -c "import wildfirewatch, pandas, numpy, geopandas, shapely, pyarrow, sklearn"
python -m pytest -v
```

Results:

- `pip install -e .` succeeded (wildfirewatch 0.1.0 editable).
- `pip install -r requirements.txt` succeeded; all listed packages already satisfied.
- Core imports succeeded.

Installed versions on this machine:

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

No install failure was observed. Lower bounds in `requirements.txt` are loose
(`pandas>=2.1` vs installed pandas 3), which is acceptable now but should be
tightened before a graded freeze.

## Data availability

Raw datasets present:

| Dataset | Path | Status |
| --- | --- | --- |
| Historical wildfires | `data/raw/wildfire/fp-historical-wildfire-data-2006-2025.csv` | Present; 27,828 rows |
| Township polygons | `data/raw/spatial/alberta_townships.gpkg` / `.geojson` | Present; **7,237** polygons, unique `TRM`, CRS EPSG:4326, 0 invalid geometries |
| Township centroids | `data/raw/spatial/alberta_township_centroids.csv` | Present; 7,237 rows. CSV had stripped leading zeros; loader now pads `TRM` to 6 digits. Keys now match polygons. |
| Daymet extracts | `data/raw/weather/daymet/` | Empty (only `.gitkeep`) |
| Data dictionary PDF | listed in original tree | **Not present** |

Derived (this audit):

- `data/interim/wildfire_cleaned.csv` — 27,828 rows; `event_date` from `REPORTED_DATE`
- `data/interim/wildfires_with_township_assignment.csv` — 27,825 assigned, 3 unmatched
- `data/interim/unmatched_wildfires.csv` — 3 records preserved

Wildfire schema (actual headers): `YEAR`, `FIRE_NUMBER`, `LATITUDE`,
`LONGITUDE`, `REPORTED_DATE`, `DISCOVERED_DATE`, `FIRE_START_DATE`, plus
incident-time weather (`TEMPERATURE`, `RELATIVE_HUMIDITY`, `WIND_SPEED`, …).
Those incident fields must not be model features.

Date audit on the raw extract:

- `REPORTED_DATE`: 0 missing; range 2006-04-02 to 2025-12-16
- `YEAR != REPORTED_DATE.year`: **355** records (flagged, not dropped)
- `DISCOVERED_DATE` missing: 5,851
- `FIRE_START_DATE` missing: 719

## Spatial reference checks

Computed after disabling nearest-neighbor snapping:

| Check | Observed | Prior reference |
| --- | --- | --- |
| Township polygons | 7,237 | 7,237 |
| Wildfire records | 27,828 | 27,828 |
| Assigned | 27,825 | 27,825 |
| Unmatched | 3 | 3 |
| Townships with fires | 3,665 | 3,665 |
| Townships without fires | 3,572 | 3,572 |

Unmatched fires (left unmatched on purpose):

| fire_id | latitude | longitude |
| --- | --- | --- |
| 2007-CWF172 | 49.645117 | -114.668200 |
| 2009-LWF134 | 56.045233 | -110.000917 |
| 2009-CWF153 | 50.585333 | -115.076067 |

`2009-LWF134` sits on the eastern longitude bound (~110°W). These three should
be inspected on a map before any decision to drop them.

## Broken or incomplete modules (before / after)

### Confirmed bugs, fixed

1. **Event date** used `DISCOVERED_DATE` with `FIRE_START_DATE` fallback.
   Now uses `REPORTED_DATE` only.
2. **Same-day target.** Panel date `t` was labeled with fires on day `t`.
   Target is now `reported_next_day` = fire reported on `t+1`.
3. **Nearest-township fill** assigned unmatched points. Removed; unmatched
   rows kept with null `TRM`.
4. **Study area** selected top 200 townships by fire count. Script 04 wrote
   contiguous-cluster diagnostics; `train_mf10_rank1_expanded` is now the
   approved region (`study_area.finalized: true`). See `docs/study_area.md`.
5. **Rolling weather** used `shift(1)`, excluding day `t`. With a next-day
   target, end-of-day `t` weather is valid. Rolling windows now include `t`
   and still exclude future days.
6. **Centroid `TRM`** lost leading zeros when pandas read the CSV. Loader
   reads `TRM` as string and zero-pads numeric codes to width 6.
7. **Dataset builder always wrote** `data/processed/modeling/township_day.parquet`,
   which let a unit test leak synthetic rows into project data. Write is now
   opt-in via `output_path`.
8. **Config/docs** still described discovery-day ignition. Updated.
9. **`pyproject.toml`** lacked runtime dependencies.

### Incomplete, not finalized (by design)

- Daymet not downloaded for the approved 76 townships (2006 pilot only, other TRMs).
- Study region chosen: `train_mf10_rank1_expanded` (76 townships).
- Models not trained.
- Notebooks still describe the old same-day / discovery-date story.
- Catalog Daymet V4 R1 covers through 2025; local extracts for the study area do not.

## Methodology inconsistencies (identified and addressed)

| Topic | Previous code | Required | Action |
| --- | --- | --- | --- |
| Event date | Discovery/start | `REPORTED_DATE` | Fixed |
| Target | Same-day ignition | `Y(i, t+1)` | Fixed |
| Spatial unmatched | Nearest 2.5 km | Preserve unmatched | Fixed |
| Study area | Top 200 by count | Contiguous region + negatives | `train_mf10_rank1_expanded` approved |
| Weather vars | included `dayl`, omitted `swe` | tmin, tmax, prcp, vp, srad, swe | Config/client updated; no download |
| Incident weather | not used, but not guarded | Must not be predictors | Dropped if present; excluded from `feature_columns` |
| Rolling leakage | shifted (conservative) | No future; cutoff at t | Rolling includes t only |

Ambiguity left open (not guessed):

- Whether prediction date `t` should be restricted to fire season only, while
  `t+1` labels can fall on 1 November (season ends October). Current panel
  still filters weather rows to April–October.
- How to treat the 355 YEAR / `REPORTED_DATE` year mismatches in reports
  (kept and flagged).
- (Resolved) Study region is `train_mf10_rank1_expanded` (76 townships,
  including zero-fire neighbors).

## Existing tests and results

Command: `python -m pytest -v`

**21 passed**, 0 failed.

Coverage added/updated:

1. Report on day `t+1` → target 1 on prediction date `t`
2. Report on day `t` does not label date `t`
3. Multiple fires same township-date → one positive, count > 1
4. Township-days without reports stay 0
5. Rolling weather does not use future observations
6. Missing/invalid `TRM` excluded from labels; unmatched spatial join stays NA
7. Duplicate township-date weather rows collapsed
8. `REPORTED_DATE` is the event date; configs consistent
9. Contiguous cluster helper is diagnostic (includes a neighbor as
   `negative_candidate`)

## Recommended next steps (not done)

1. Map the three unmatched fires.
2. Study region approved (`train_mf10_rank1_expanded`).
3. Download Daymet only for the approved 76 townships, years 2006–2025. Do not
   start that download until explicitly requested.
4. Align notebooks with next-day / `REPORTED_DATE` methodology.
5. Optionally create a Python 3.12 virtualenv for the course submission.
6. Decide how 2024–2025 fire years are handled given Daymet’s last complete year.

## Safe fixes applied in this audit

See the accompanying chat summary for the modified/created file lists.
Raw wildfire and township files were not overwritten. Interim assignment
products were regenerated so `event_date` and unmatched handling match the
corrected methodology.

# WildfireWatch

Next-day wildfire report risk for 76 townships in the Alberta foothills.

For each township and each day of the fire season (April–October), WildfireWatch
estimates the chance that a new wildfire is **reported in that township
tomorrow**. The goal is a short daily list of townships to watch, about 10 alerts
a day.

ENSF 611 group project. Group report: `reports/group_report/group_report.md`.

## Result in one paragraph

We compared logistic regression, a decision tree and a random forest trained on
weather only (the models in our proposal) against a simple **historical list**
that always flags the townships with the most past fires. The weather-only models
were barely better than random at picking townships. We then built **B10**, a
shallow gradient-boosted model that also uses each township's fire history,
dryness and recent nearby fires. On the untouched test years (2023–2025, 134
reports), B10 caught **79 of 134 reports (59%) with 9.6 alerts a day**. The
historical list with the same number of alerts caught 72.2 (54%). B10 is ahead by
6.8 reports, but the 95% interval (−1.7 to +15.7) includes zero, so we can't
call it a proven improvement.

| Test 2023–2025 | AP | ROC-AUC | Recall at 10 alerts/day |
| --- | ---: | ---: | ---: |
| **B10** (final model) | **0.038** | **0.85** | 54.5% |
| Historical list | 0.010 | 0.81 | 55.2% |
| Random forest | 0.019 | 0.73 | 16.4% |
| Logistic regression | 0.006 | 0.67 | 17.9% |
| Decision tree | 0.006 | 0.64 | 15.1% |
| Random choice | 0.003 | 0.50 | 13.2% |

Full results: `reports/final_test/run_1/` and `docs/final_evaluation.md`.

---

## Quick start for TAs

Needs Python 3.11 or newer (tested with 3.14 on Windows).

### 1. Install

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 2. Add the dataset

The data is too large for GitHub, so it is shipped separately as
`WildfireWatch-Shared-Data.zip` (about 106 MB zipped, 226 MB unzipped). It is in
our submission folder. It is also on OneDrive:
https://uofc-my.sharepoint.com/:f:/g/personal/gautam_patel1_ucalgary_ca/IgBTUQmscXTZQJxzr1YVU-a2Aeyw4LarPMqVCs0BwKgQZ88?e=PBVH4u

Unzip it and copy the inner `data/` folder into the repository root, next to
`config/`, `scripts/` and `src/`:

```
Wildfire-Watch/
├── config/
├── data/            <- from WildfireWatch-Shared-Data/release-2026-11-18/data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── scripts/
└── src/
```

`SHA256SUMS.csv` in the zip lists a checksum for every file if you want to check them.

### 3. Check that it works

```bash
python -m pytest -q
```

All tests should pass (212 at the time of submission, about 1–2 minutes).

### 4. Reproduce the main result

```bash
python scripts/16_final_evaluation.py
```

This is a **dry run on the validation years (2021–2022)**. It refits B10, checks
that the frozen alert cutoff comes out the same, scores B10, LR, DT, RF and the
historical list, and writes tables and a PR/ROC figure to
`outputs/final_evaluation/validation/`. It takes about a minute. Expected output:
11.6 alerts a day and 110 of 155 reports caught.

**Please don't run the test mode.** The test years were scored exactly once
(`models/experiments/final_test_lock.json`). That run's files are committed in
`reports/final_test/run_1/`, so you can read the test results without running
anything. The script refuses a second test run unless a reason is given.

### 5. Optional: other stages

The processed data in the zip lets you start at any stage after 07. Stages 01–07
rebuild the dataset from raw files. Stage 05 downloads weather from the NASA
Daymet API, which needs internet and takes a long time, so you don't need to run it.

---

## Pipeline

Run scripts from the repository root. Each one reads the previous stage's
output. Notebooks in `notebooks/` show the same stages with figures and notes.

| # | Script | What it does | Main output |
| --- | --- | --- | --- |
| 01 | `01_audit_wildfire_data.py` | Loads and validates the Alberta wildfire CSV | `data/interim/wildfire_cleaned.csv` |
| 02 | `02_assign_townships.py` | Joins each fire to its township (point in polygon) | `data/interim/wildfires_with_township_assignment.csv` |
| 03 | `03_analyze_geography.py` | Fire counts per township | `data/interim/township_wildfire_summary.csv` |
| 04 | `04_select_study_area.py` | Picks the 76-township study area from 2006–2020 fires only | `data/processed/spatial/final_study_area_townships.csv` |
| 05 | `05_download_weather.py` | Downloads Daymet weather at township centroids (slow, needs internet) | `data/raw/weather/daymet/` |
| 06 | `06_process_weather.py` | Validates weather and builds a township-day weather table | `data/processed/weather/` |
| 07 | `07_build_dataset.py` | Builds the township-day dataset with the next-day label | `data/processed/ml/township_day_dataset.parquet` |
| 08 | `08_train_models.py --overwrite` | Trains baseline, LR, DT and RF on 2006–2020 | `models/trained/*.joblib` |
| 09 | `09_evaluate_models.py` | Scores those models on validation 2021–2022 | `outputs/metrics/`, `outputs/predictions/` |
| 10 | `10_plot_validation.py` | Validation figures | `outputs/figures/` |
| 11 | `11_audit_validation.py` | Checks the validation results; compares with the historical list | `outputs/validation_audit/` |
| 12 | `12_review_prioritization.py` | Daily Top-10 township rankings | `outputs/priority_review/` |
| 13 | `13_hybrid_ranking.py` | Historical rate + weather blend | `outputs/hybrid_ranking/` |
| 14 | `14_alert_budget.py` | Lets weather decide how many alerts each day gets | `outputs/alert_budget/` |
| 15 | `15_model_experiments.py` | New features and models with time-based cross-validation; B10 comes from here | `outputs/experiments/` |
| 16 | `16_final_evaluation.py` | Final evaluation of B10 and the original models | `outputs/final_evaluation/` |
| 17 | `17_interpret_models.py` | What each model relies on (validation years only) | `outputs/interpretation/` |
| 18 | `18_map_risk.py [--split test]` | Township risk maps, daily slider map and township ranking from script 16's scores | `outputs/maps/`, `outputs/metrics/`, `outputs/tables/` |

Scripts 10–14 need `outputs/predictions/validation_predictions.csv`, which script
09 writes. Do not use `09_evaluate_models.py --evaluate-test`: it has no lock.
The final test is script 16. Script 18 maps the validation dry run of script 16
by default; `--split test` maps the committed test run in `reports/final_test/run_1/`
and scores nothing.

## Setup of the problem

- **Unit:** one township on one day of the fire season (April 1 – October 31).
- **Label:** 1 if at least one wildfire is reported in the township the next day
  (`REPORTED_DATE`). Features only use information up to the current day.
- **Study area:** 76 neighbouring townships in the southern foothills, chosen
  using 2006–2020 fires only (`docs/study_area.md`).
- **Time-based split:** train 2006–2020, validation 2021–2022, test 2023–2025.
  About 0.3–0.5% of township-days have a report.
- **Original models (proposal):** seasonal baseline, logistic regression,
  decision tree, random forest, on 60 weather and calendar features.
- **Final model B10:** `HistGradientBoostingClassifier` (shallow, no class
  weights) on 22 features: calendar, dryness, township fire history and nearby
  fires. It sends an alert when the score is at least 0.00722, a cutoff fixed on
  2018–2020 to give about 10 alerts a day.

## Repository layout

```
config/             years, file paths, model settings (YAML)
src/wildfirewatch/  the Python package: data, spatial, weather, features, models, evaluation, visualization
scripts/            pipeline stages 01–17 (table above)
notebooks/          the same stages with figures and notes
tests/              pytest unit tests
models/trained/     the saved original models (LR, DT, RF, baseline)
models/experiments/ B10 metadata and the final test lock
reports/            final test results, group report
docs/               methods, audits and decision notes (see below)
data/               not in git; see "Add the dataset"
outputs/            not in git; created when scripts run
```

### Where to read more

| Doc | Topic |
| --- | --- |
| `docs/methodology.md` | Label, split, models |
| `docs/study_area.md` | How the 76 townships were chosen |
| `docs/data_dictionary.md` | Fields used from each source |
| `docs/validation_audit.md` | Why the weather-only models struggled |
| `docs/model_experiments.md` | Feature groups, cross-validation, how B10 was chosen |
| `docs/final_evaluation.md` | How the test was protected and run |
| `docs/model_interpretation.md` | What the models rely on |
| `docs/geographic_visualization.md` | Risk maps, daily slider map and township ranking |

## Data sources

- **Wildfire records:** Government of Alberta, *Historical wildfire data
  2006–2025* (`fp-historical-wildfire-data-2006-2025.csv`), Alberta Wildfire,
  Open Government Licence – Alberta. <!-- TODO: add the dataset link from our proposal -->
- **Weather:** Thornton, M.M., Shrestha, R., Wei, Y., Thornton, P.E., Kao, S-C.,
  and Wilson, B.E. (2022). *Daymet: Daily Surface Weather Data on a 1-km Grid for
  North America, Version 4 R1.* ORNL DAAC, Oak Ridge, Tennessee, USA.
  https://doi.org/10.3334/ORNLDAAC/2129. Downloaded with the Daymet Single Pixel
  API (https://daymet.ornl.gov/single-pixel/api/data).
- **Township polygons:** Alberta Township System (ATS) layer, Government of
  Alberta geospatial services (https://geospatial.alberta.ca/mimas/rest/services/).
- **Software:** scikit-learn (Pedregosa et al., 2011, *JMLR* 12, 2825–2830),
  pandas, GeoPandas, NumPy, Matplotlib.

## Working on the repo

`main` is the project skeleton; work happens on `dev`. Don't commit the raw
wildfire CSVs, Daymet downloads or processed parquet files (they are in
`.gitignore`). The saved original models in `models/trained/` and the final test
results in `reports/final_test/` are committed on purpose.

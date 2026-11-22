# WildfireWatch

Township-day wildfire occurrence modeling for Alberta.

We link Alberta's historical wildfire records to Alberta Township System (ATS)
polygons, add NASA Daymet weather at each township centroid, and train
interpretable classifiers that estimate the daily chance of a wildfire report
during the fire season.

## Project layout

The code is organised as a linear pipeline: audit → spatial join → study-area
selection → weather download → dataset build → models → evaluation.

Install the package in editable mode so the notebooks and scripts use the same
code:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
pip install -r requirements.txt
```

(On macOS/Linux, activate with `source .venv/bin/activate` instead.)

Put the Alberta historical wildfire CSV here:

`data/raw/wildfire/fp-historical-wildfire-data-2006-2025.csv`

The township polygons go in `data/raw/spatial/`.

## Pipeline

```bash
python scripts/01_audit_wildfire_data.py
python scripts/02_assign_townships.py
python scripts/03_analyze_geography.py
python scripts/04_select_study_area.py
python scripts/05_download_weather.py
python scripts/06_process_weather.py
python scripts/07_build_dataset.py
python scripts/08_train_models.py --overwrite
python scripts/09_evaluate_models.py
# Final hold-out only after model and threshold selection:
# python scripts/09_evaluate_models.py --evaluate-test
```

The notebooks in `notebooks/` follow the same stages and are where we do
exploration and make figures.

## Modeling notes

- Unit of analysis: township × prediction date `t` during the fire season (April–October).
- Label: at least one wildfire reported in that township on day `t+1` (`REPORTED_DATE`).
- Study area: 76 contiguous foothills townships (`train_mf10_rank1_expanded`;
  see `docs/study_area.md`).
- Split: temporal (train 2006–2020, validation 2021–2022, test 2023–2025).
- Models: seasonal-rate baseline, logistic regression, decision tree, random forest.
- Training input: `data/processed/ml/township_day_dataset.parquet` and `feature_columns.csv`.
- Evaluation uses the validation years (2021–2022) by default. Scoring the test set needs `--evaluate-test`.

More detail is in `docs/methodology.md`, `docs/model_documentation.md`,
`docs/architecture.md`, and the EDA write-up in `reports/eda_report.md`.

## GitHub

`main` only holds the project skeleton (layout, configs, install files). Day-to-day work happens on `dev`.

Don't commit raw wildfire CSVs, Daymet downloads, processed parquet files, or trained models. Keep those on your own machine. The shared data release can be copied into `data/`, which is already in `.gitignore`.

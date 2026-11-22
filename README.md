# WildfireWatch

Township-day wildfire occurrence modeling for Alberta.

WildfireWatch joins historical Alberta wildfire records to Alberta Township
System (ATS) polygons, attaches NASA Daymet weather at township centroids, and
trains interpretable classifiers to estimate daily ignition risk during fire
season.

## Project layout

The repository follows a linear pipeline: audit → spatial join → study-area
selection → weather download → dataset build → models → evaluation.

Install the package in editable mode so notebooks and scripts share one
codebase:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
pip install -r requirements.txt
```

Place the Alberta historical wildfire CSV at:

`data/raw/wildfire/fp-historical-wildfire-data-2006-2025.csv`

Township polygons already live in `data/raw/spatial/`.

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
python scripts/10_map_validation_risk.py   # validation risk maps + township ranking
# Final hold-out only after model and threshold selection:
# python scripts/09_evaluate_models.py --evaluate-test
```

Notebooks in `notebooks/` mirror the same stages for exploration and figures.

## Modeling notes

- Unit of analysis: township × prediction date `t` during fire season (April–October).
- Label: at least one wildfire reported in that township on day `t+1` (`REPORTED_DATE`).
- Study area: 76 contiguous foothills townships (`train_mf10_rank1_expanded`;
  see `docs/study_area.md`).
- Split: temporal (train 2006–2020, validation 2021–2022, test 2023–2025).
- Models: seasonal-rate baseline, logistic regression, decision tree, random forest.
- Training input: `data/processed/ml/township_day_dataset.parquet` and `feature_columns.csv`.
- Default evaluation uses validation (2021–2022) only; the test set requires `--evaluate-test`.

See `docs/methodology.md`, `docs/model_documentation.md`, and `docs/architecture.md`.

## GitHub

`main` is just the project skeleton (layout, configs, install files). Work happens on `dev`.

Don't commit raw wildfire CSVs, Daymet downloads, processed parquet files, or trained models. Those stay on your machine.

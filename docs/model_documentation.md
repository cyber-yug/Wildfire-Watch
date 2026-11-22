# Model documentation

## Input

The township-day panel used for all modeling:

`data/processed/ml/township_day_dataset.parquet`

The approved predictors:

`data/processed/ml/feature_columns.csv`

The panel is not rebuilt during training. These identity and leakage columns
must never go into `X`: `TRM`, `date`, `year`, `split`, `report_date`,
`n_reports_next_day`, `week`, and the target `reported_next_day`.

## Splits

| Split | Years | Role |
| --- | --- | --- |
| Train | 2006–2020 | Fit estimators, scalers, and seasonal-prior rates |
| Validation | 2021–2022 | Model selection, hyperparameter search, decision threshold |
| Test | 2023–2025 | Final evaluation only |

Expected row counts (checked against `split.expected` in `config/model.yaml`):

| Split | Rows | Positives |
| --- | --- | --- |
| Train | 243,960 | 1,265 |
| Validation | 32,528 | 155 |
| Test | 48,792 | 134 |

Only about 0.48% of rows are positive, so accuracy is not a useful headline
metric.

## Estimators

Each model is saved to `models/trained/<name>.joblib` as
`{"model": estimator, "features": [...], "random_seed": 42, ...}`.

| Name | Estimator | Notes |
| --- | --- | --- |
| baseline | `SeasonalPriorBaseline` | Month-specific positive rates from the training labels only |
| logistic_regression | `Pipeline(StandardScaler, LogisticRegression)` | Scaler is fitted on training rows inside the pipeline |
| decision_tree | `DecisionTreeClassifier` | No feature scaling (split-based model) |
| random_forest | `RandomForestClassifier` | No feature scaling |

The sklearn classifiers use `class_weight='balanced'` by default. This only
reweights the training loss, so the output of `predict_proba` should not be
read as a calibrated probability. Check the Brier score and reliability
diagrams before interpreting the scores as frequencies.

## Thresholds

Threshold-independent metrics: PR-AUC (`average_precision`), ROC-AUC, Brier.

Threshold-dependent metrics (precision, recall, F1, accuracy, confusion
matrix) are reported at two cutoffs:

1. `0.50`
2. the cutoff that maximises F1 on the 2021–2022 validation labels

We never tune the cutoff on the test set.

## Hyperparameter search (optional)

`scripts/08_train_models.py --tune` fits every grid point on the training
years and picks the one with the best validation average precision. The grids
in `config/model.yaml` are small (6 logistic, 9 tree, 8 forest points), and
there is no row-level shuffle split. The test frame should not be passed to
`select_hyperparameters`.

## Commands

```bash
python scripts/08_train_models.py --overwrite
python scripts/09_evaluate_models.py
python scripts/09_evaluate_models.py --evaluate-test
```

By default the evaluation script only writes validation results. Adding
`--evaluate-test` runs a separate test-scoring step, which we only do once the
model and threshold have been chosen.

## Artifact locations

| Path | Contents |
| --- | --- |
| `models/trained/` | Fitted joblib estimators |
| `models/metadata/` | Feature list, config snapshot, seed, selected hyperparameters |
| `outputs/metrics/` | Threshold-independent/dependent metric CSVs and `validation_report.md` |
| `outputs/tables/` | Copies of the metric tables |
| `outputs/predictions/` | Township-day predicted probabilities (no test file unless `--evaluate-test` is used) |

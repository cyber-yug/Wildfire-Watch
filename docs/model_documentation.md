# Model documentation

## Input

Authoritative township-day panel:

`data/processed/ml/township_day_dataset.parquet`

Approved predictors:

`data/processed/ml/feature_columns.csv`

Do not rebuild this panel during training. Identity and leakage columns that
must never enter `X` include `TRM`, `date`, `year`, `split`, `report_date`,
`n_reports_next_day`, `week`, and the target `reported_next_day`.

## Splits

| Split | Years | Role |
| --- | --- | --- |
| Train | 2006–2020 | Fit estimators, scalers, and seasonal-prior rates |
| Validation | 2021–2022 | Model selection, hyperparameter search, decision threshold |
| Test | 2023–2025 | Reserved final evaluation only |

Validated row counts (enforced by `config/model.yaml` `split.expected`):

| Split | Rows | Positives |
| --- | --- | --- |
| Train | 243,960 | 1,265 |
| Validation | 32,528 | 155 |
| Test | 48,792 | 134 |

The positive rate is about 0.48%. Accuracy is not the primary metric.

## Estimators

Artifacts are stored in `models/trained/<name>.joblib` as
`{"model": estimator, "features": [...], "random_seed": 42, ...}`.

| Name | Estimator | Notes |
| --- | --- | --- |
| baseline | `SeasonalPriorBaseline` | Month-specific positive rates from **training labels only** |
| logistic_regression | `Pipeline(StandardScaler, LogisticRegression)` | Scaler fitted on train rows inside the pipeline |
| decision_tree | `DecisionTreeClassifier` | No feature scaling (split-based model) |
| random_forest | `RandomForestClassifier` | No feature scaling |

`class_weight='balanced'` is the default for the sklearn classifiers. It
reweights the training loss; **`predict_proba` is not a calibrated
probability**. Use Brier score and reliability diagrams before any
frequency-style reading of the scores.

## Thresholds

Threshold-independent metrics: PR-AUC (`average_precision`), ROC-AUC, Brier.

Threshold-dependent metrics (precision, recall, F1, accuracy, confusion
matrix) are reported at:

1. `0.50`
2. A **validation-selected** cutoff that maximises F1 on 2021–2022 labels

The cutoff is never optimised on the test set.

## Hyperparameter search (prepared, not required)

`scripts/08_train_models.py --tune` fits each grid point on train and selects
by validation average precision. The grids in `config/model.yaml` are small
(6 logistic, 9 tree, 8 forest points). There is no row-level shuffle split.
Do not pass the test frame into `select_hyperparameters`.

## Commands

```bash
python scripts/08_train_models.py --overwrite
python scripts/09_evaluate_models.py
python scripts/09_evaluate_models.py --evaluate-test
```

Default evaluation writes validation-focused artifacts only. `--evaluate-test`
adds a separate test scoring stage after model and threshold selection.

## Artifact locations

### Making the validation plots

To run the initial evaluation and make the plots, use these commands from
the project folder:

```bash
python scripts/09_evaluate_models.py
python scripts/10_plot_validation.py
```

If you already have the evaluation results, just run the second command.
It reads `outputs/metrics/threshold_independent_metrics.csv` and
`threshold_dependent_metrics.csv` and uses the validation rows only.
It does not need the model files or the full dataset, and it does not run
any test-set evaluation.

The plots are saved in `outputs/figures/`:

- `validation_ap_comparison.png`: compares the models using average precision (AP).
- `validation_confusion_matrices.png`: shows the actual township-day counts.
- `validation_confusion_matrices_normalized.png`: shows percentages within each
  actual class, making the missed and detected reports easier to compare.

Both confusion matrix versions are useful. The counts show how many reports
were missed and how many false alarms each model produced. In the percentage
version, each nonempty row adds up to 100%. The bottom-right cell is recall:
the percentage of actual reports the model detected. If an actual class has
no cases, its row is shown as `n/a`.

For this first evaluation, we chose each model's threshold by its highest F1
on the 2021-2022 validation data. We then used that same data to evaluate it,
so the threshold-based results may be optimistic. We will check final test
performance after the team agrees on the model and threshold. The models
also produce different numbers of alerts, which is worth keeping in mind
when comparing the confusion matrices.

The `outputs/` folder is ignored by Git, so the plots will not be included in
the PR. Share the PNG files and the two metric CSVs separately with the team.
With those CSVs and the plotting code, anyone can recreate the figures.

### Saved evaluation artifacts

| Path | Contents |
| --- | --- |
| `models/trained/` | Fitted joblib estimators |
| `models/metadata/` | Feature list, config snapshot, seed, selected hyperparameters |
| `outputs/metrics/` | Independent/dependent metric CSVs and `validation_report.md` |
| `outputs/tables/` | Copies of metric tables |
| `outputs/predictions/` | Township-day predicted probabilities (no test file unless opted in) |
| `outputs/tables/township_risk_ranking_validation.csv` | Per model and township: mean validation score, risk rank and percentile, observed fire days |
| `outputs/metrics/township_prioritization_validation.csv` | Recall at top k townships, random expectation, Spearman rank correlation |
| `outputs/metrics/daily_prioritization_validation.csv` | Recall at top k with townships ranked within each prediction date |
| `outputs/maps/validation_risk_maps.png`, `validation_risk_map.html`, `validation_daily_risk_map.html` | Validation risk maps and daily slider map from `scripts/10_map_validation_risk.py` (see `docs/geographic_visualization.md`) |

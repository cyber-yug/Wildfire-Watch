# Methodology

## Question

For each Alberta township `i` and prediction date `t`, we estimate the
probability that at least one wildfire is reported in township `i` on day
`t+1`.

\[
Y(i, t+1) = 1
\]
if at least one wildfire has `REPORTED_DATE` on calendar day `t+1` in township
`i`, and 0 otherwise.

The model can only use information that is available by the end of day `t`.

## Event date

`REPORTED_DATE` is the event date. `DISCOVERED_DATE` and `FIRE_START_DATE` are
kept for auditing but are never used in place of it for the label.

## Spatial unit

We use the official Alberta Township System polygons as the analysis grid.
Fires are assigned to townships with a point-in-polygon test in EPSG:3400.
Records that don't fall inside any polygon stay unmatched and are looked at
separately; they are not moved to the nearest township.

## Study area

The approved region is `train_mf10_rank1_expanded`: 76 queen-adjacent ATS
townships in the Alberta foothills. Membership was decided using training-era
reports only (2006–2020). Zero-fire and low-activity townships that border or
sit inside the cluster are kept. The count-based "top N" lists were only used
as diagnostics and are not the study area.

See `docs/study_area.md` for the reasoning, limitations and township list.

## Weather

Daymet V4 R1 weather is requested at each township centroid. The Single Pixel
tool returns the nearest 1 km grid cell, not an average over the township. The
variables are `tmin`, `tmax`, `prcp`, `vp`, `srad` and `swe`. Rolling features
use observations up to and including day `t` and never use day `t+1` or later.
Missing Daymet days are not filled in.

The incident-time weather fields in the wildfire extract (`TEMPERATURE`,
`RELATIVE_HUMIDITY`, `WIND_SPEED`, and similar columns) are not used as
predictors.

## Validation

The splits are strictly temporal:

- Train: 2006–2020
- Validation: 2021–2022
- Test: 2023–2025

The test window stops at 2025, the project end year, which is also the last
year in the Daymet V4 R1 catalog. No years are dropped quietly when weather is
missing: missing weather has to be reported, and it blocks feature
construction for the affected township-days.

## Exploratory analysis

The EDA (`notebooks/07_exploratory_data_analysis.ipynb`, summarised in
`reports/eda_report.md`) uses the training years for anything that could
influence feature or model choices. The validation and test years only appear
in descriptive overviews.

## Models

1. Seasonal-prior baseline (month-specific positive rates from the training labels only)
2. L2-regularised logistic regression (`StandardScaler` + `LogisticRegression` in one Pipeline)
3. Depth-limited decision tree (unscaled)
4. Random forest with balanced class weights (unscaled)

Estimators, scalers and the seasonal prior are all fitted on 2006–2020 only.
Hyperparameters and the decision threshold (max F1) are chosen on 2021–2022.
The 2023–2025 test set is only scored with `--evaluate-test`, after those
choices have been fixed.

`class_weight='balanced'` reweights the loss; it does not calibrate the
probabilities. With only about 0.5% positives, our main metrics are PR-AUC,
precision, recall and F1.

See `docs/model_documentation.md`.

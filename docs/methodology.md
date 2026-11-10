# Methodology

## Question

For each Alberta township `i` and prediction date `t`, estimate the probability
that at least one wildfire is **reported** in township `i` on day `t+1`.

\[
Y(i, t+1) = 1
\]
if at least one wildfire has `REPORTED_DATE` on calendar day `t+1` in township
`i`; otherwise 0.

The model may use only information available by the end of day `t`.

## Event date

`REPORTED_DATE` is the event timestamp. `DISCOVERED_DATE` and `FIRE_START_DATE`
are retained for audit and are never substituted into the label.

## Spatial unit

Official Alberta Township System polygons are the analysis grid. Fires are
joined with a point-in-polygon test in EPSG:3400. Unmatched records are kept
unmatched and investigated; they are not snapped to the nearest township.

## Study area

The approved region is `train_mf10_rank1_expanded`: 76 queen-adjacent ATS
townships in the Alberta foothills. Membership used **training-era reports
only (2006–2020)**. Zero-fire and low-activity townships that touch or sit
inside that cluster are kept. Count-based “top N” shortlists remain
diagnostics and are not the study area.

See `docs/study_area.md` for rationale, limitations, and the township list.

## Weather

NASA Daymet V4 R1 is requested at township centroids. The Single Pixel tool
returns the **nearest 1 km grid cell**, not a township-wide average. Candidate
variables: `tmin`, `tmax`, `prcp`, `vp`, `srad`, `swe`. Rolling features use
observations through day `t` and must not use day `t+1` or later. Missing
Daymet days are not filled.

Incident-time fields on the wildfire extract (`TEMPERATURE`,
`RELATIVE_HUMIDITY`, `WIND_SPEED`, and related columns) are not predictors.

## Validation

Splits are strictly temporal:

- Train: 2006–2020
- Validation: 2021–2022
- Test: 2023–2025

The test window is capped at the project end year (2025), which matches the
Daymet V4 R1 catalog extent. Years are not dropped silently when weather is
missing; missing weather must be reported and blocks feature construction for
those township-days.

## Models

1. Seasonal-prior baseline (month-specific positive rates from training labels only)
2. L2-regularized logistic regression (`StandardScaler` + `LogisticRegression` in one Pipeline)
3. Depth-limited decision tree (unscaled)
4. Random forest with balanced class weights (unscaled)

Estimators, scalers, and the seasonal prior are fit on 2006–2020 only.
Hyperparameters and the decision threshold (max F1) are chosen on 2021–2022.
The 2023–2025 test set is scored only with `--evaluate-test` after that
selection is frozen.

`class_weight='balanced'` is a loss reweighting, not probability calibration.
Primary metrics under ~0.5% positives are PR-AUC, precision, recall, and F1.

See `docs/model_documentation.md`.

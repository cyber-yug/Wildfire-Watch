# WildfireWatch: Exploratory Data Analysis Report

This report summarises the exploratory analysis of the final township-day
dataset for our next-day wildfire reporting model. The goal is to predict, for
each of the 76 approved foothills townships, whether at least one wildfire
will be reported there the next day (`reported_next_day`).

- Dataset: `data/processed/ml/township_day_dataset.parquet` (shared data release of 2026-11-18)
- Notebook: `notebooks/07_exploratory_data_analysis.ipynb` (re-running it recreates every figure and table below)
- Figures: `reports/figures/eda/`
- Tables: `reports/tables/eda/`

## 1. Scope and approach

We used the dataset, the 60 approved features, the target definition, the
76-township study area and the temporal splits exactly as delivered. Nothing
was rebuilt or changed, and the input files still match the checksums in the
shared release.

Anything that could influence feature or model choices was done on the
training years (2006–2020) only. Validation (2021–2022) and test (2023–2025)
data only show up in the dataset overview, the quality checks, the class counts
per split and the year-by-year chart, and we did not base any decision on
them.

Because positives are rare, rates are shown with 95% Wilson confidence
intervals. With about 244,000 training rows almost every statistical test comes
out significant, so we focus on effect sizes (Cohen's d and single-feature ROC
AUC) instead of p-values. No models were trained as part of the EDA.

## 2. Dataset overview

| Item | Value |
| --- | --- |
| Rows × columns | 325,280 × 68 |
| One row per | township (`TRM`) and prediction date `t`, 1 April to 31 October |
| Townships / dates | 76 / 4,280 (2006-04-01 to 2025-10-31) |
| Columns | 2 keys, 7 base Daymet weather, 49 lag/rolling weather, 4 calendar, 3 label metadata, 3 split/time metadata |
| Model features | 60 (numeric, no missing values) |
| Memory in pandas | about 177 MB |

## 3. Data quality

All 21 checks passed.

- The grid is complete: 76 townships × 4,280 days = 325,280 rows, exactly 4,280 rows per township and no duplicate `(TRM, date)` pairs. The townships match the approved study-area file.
- Split sizes match `config/model.yaml`: train 243,960 rows with 1,265 positives, validation 32,528 with 155, test 48,792 with 134.
- None of the features have missing values. `report_date` is empty on the 323,726 negative rows, which is how it is supposed to work.
- The target is binary, equals `n_reports_next_day > 0`, and every positive has `report_date = date + 1`.
- The weather values make physical sense (no `tmin` above `tmax`, no negative `prcp`, `swe` or `srad`, and `vp` is always positive). `tavg` is exactly `(tmin + tmax) / 2`.
- We recomputed the lag and rolling features ourselves and they match the stored values, so none of them use data from after day `t`.
- The feature list contains no leakage columns, and no feature is constant or infinite.
- One small boundary effect comes from the design: a report on 1 November labels 31 October, while a report on 1 April would need a 31 March row that isn't in the panel. That is why `docs/study_area.md` mentions 1,266 training positives (counted by report date) while the panel has 1,265.

## 4. Target class distribution

![Target class distribution](figures/eda/fig01_target_class_distribution.png)

| Subset | Years | Rows | Positives | Negatives | % positive | Negatives per positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Overall | 2006–2025 | 325,280 | 1,554 | 323,726 | 0.478% | 208 |
| Train | 2006–2020 | 243,960 | 1,265 | 242,695 | 0.519% | 192 |
| Validation | 2021–2022 | 32,528 | 155 | 32,373 | 0.477% | 209 |
| Test | 2023–2025 | 48,792 | 134 | 48,658 | 0.275% | 363 |

The classes are extremely unbalanced. A model that always predicts "no report"
would already be 99.5% accurate, so accuracy tells us very little. PR-AUC,
precision, recall and F1 are the metrics that matter here.

In 281 of the 1,265 positive training township-days (22%), more than one fire
was reported on the same day, with a maximum of 19. The binary target treats
these the same as a single report.

The test years have a lower positive rate. We only note this as a description,
but it does mean test precision will probably come out lower than validation
precision even if the model is equally good.

## 5. Reporting by year

![Yearly reporting trend](figures/eda/fig02_yearly_reporting_trend.png)

In the training years there were on average 84 positive township-days per year
(SD 17.6), ranging from 50 in 2019 to 115 in 2017. There is no steady upward or
downward trend over 2006–2020 (Spearman ρ = −0.17, p = 0.55), so the changes
look like normal year-to-year variation.

The number of reports varies even more than the number of positive days. In
2012 there were 234 reports on 112 positive days (2.1 per day), compared with
about 1.3–1.5 in a typical year.

## 6. Seasonal, monthly and day-of-week patterns (training years)

![Monthly and weekly seasonality](figures/eda/fig03_monthly_seasonal_pattern.png)

| Month | Apr | May | Jun | Jul | Aug | Sep | Oct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Positive rate | 0.30% | 0.86% | 0.42% | 0.66% | 0.81% | 0.41% | 0.16% |
| Share of positives | 8% | 24% | 11% | 18% | 23% | 11% | 4% |

The season has two peaks. The first is in May, during snowmelt and before the
vegetation greens up, and the second runs through July and August. October is
quiet.

The weekly view shows sharp spikes on the statutory long weekends (Victoria
Day, Canada Day, Heritage Day and Labour Day). The busiest 7-day window,
starting 13 May, has a positive rate of 1.82%, which is 3.5 times the average.

![Day-of-week and long-weekend effect](figures/eda/fig05_report_weekday_train.png)

| Report day | % of days | % of positives | Positive rate | Compared with Tue–Fri |
| --- | ---: | ---: | ---: | ---: |
| Tue–Fri | 56.9% | 25.8% | 0.23% | 1.0× |
| Other Monday | 12.2% | 8.4% | 0.35% | 1.5× |
| Other Sat/Sun | 24.2% | 28.1% | 0.60% | 2.6× |
| Statutory long weekend | 6.6% | 37.8% | 2.98% | 12.7× |

Sundays and Mondays make up 29% of report days but 58% of positives
(χ² = 616, p < 10⁻¹²⁹). All ten report dates with the most fires fall on a long
weekend or on the Monday right after one.

This fits with many of these fires being human-caused and tied to recreation,
and probably also with more people around to report fires on busy weekends.
The approved feature set has no day-of-week or holiday information, so the
current models cannot see this pattern.

![Year × month heatmap](figures/eda/fig04_year_month_heatmap_train.png)

## 7. Township-level distribution (training years)

![Township distribution](figures/eda/fig06_township_distribution_train.png)

![Township map](figures/eda/fig07_township_map_train.png)

Reports are concentrated in a small number of townships (Gini = 0.70). The top
5 townships account for 40% of positives, the top 10 for 61%, and 7 townships
make up half. The median township has 6 positive days (IQR 2–12).

Township `028085` has the most, with 141 positive days (a 4.4% rate, about 8
times the average). `031085` has the most days with several fires at once (272
reports over 101 days).

The 29 `activity` townships hold 89% of the positives. All 12 townships with no
positives at all are in the 47-township `negative_ring`, which is what the
study-area design intended.

The features do not include a township ID or any fixed site information, and
neighbouring townships have very similar weather. We therefore expect a lot of
the difference between busy and quiet townships to show up as model error.

## 8. Weather feature distributions (training years)

![Weather distributions](figures/eda/fig08_weather_distributions_train.png)

| Feature | Median | 1st–99th percentile | Skew | % zero |
| --- | ---: | --- | ---: | ---: |
| `tmin` (°C) | 1.9 | −15.0 to 11.4 | −0.67 | 0.1 |
| `tmax` (°C) | 14.7 | −5.0 to 28.7 | −0.32 | 0.0 |
| `tavg` (°C) | 8.3 | −9.7 to 19.2 | −0.51 | 0.0 |
| `prcp` (mm/day) | 0.0 | 0 to 25.2 | 3.52 | 64.1 |
| `vp` (Pa) | 663 | 143 to 1,338 | 0.24 | 0.0 |
| `srad` (W/m²) | 354 | 84 to 643 | 0.04 | 0.0 |
| `swe` (kg/m²) | 0.0 | 0 to 443 | 3.47 | 65.1 |

The temperature variables are slightly skewed to the left. `prcp` and `swe` are
mostly zeros with long right tails, and `swe` is basically zero from June on.
Every variable follows a strong seasonal cycle, so the overall comparisons in
the next section should be read together with the month-by-month results.

## 9. Weather on days before a report vs other days (training years)

![Weather by class](figures/eda/fig09_weather_by_class_boxplots_train.png)

| Feature | Median (no report) | Median (report) | Cohen's d | Single-feature AUC | Average within-month d |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tmax` | 14.6 | 18.3 | +0.51 | 0.650 | +0.41 |
| `tavg` | 8.3 | 11.2 | +0.47 | 0.638 | +0.38 |
| `tmin` | 1.9 | 3.7 | +0.36 | 0.603 | +0.21 |
| `srad` | 353 | 407 | +0.32 | 0.598 | +0.20 |
| `vp` | 662 | 755 | +0.23 | 0.572 | +0.08 |
| `swe` | 0.0 | 0.0 | −0.25 | 0.445 | −0.27 |
| `prcp` | 0.0 | 0.0 | −0.18 | 0.446 | −0.21 |

![Positive rate by weather decile](figures/eda/fig10_positive_rate_by_weather_decile_train.png)

![Within-month SMD](figures/eda/fig11_within_month_smd_train.png)

Temperature shows the clearest link with next-day reports, and it holds within
every single month (`tmax` d between +0.31 and +0.81), so it is not just a
side effect of the season. The positive rate goes from 0.06% in the coldest
tenth of `tmax` values to 0.91% in the warmest, roughly 16 times higher.

Dry days without snow on the ground are more likely to be followed by a report.
`prcp` and `swe` both have negative effects in every month. 74% of positives
come after a dry day, compared with 64% of negatives, and the rate falls to
0.14% when `swe` is above 153 kg/m². The snow effect is strongest in April
(d = −0.68).

`srad` has a rise-then-fall shape, peaking at about 400–470 W/m². `vp` mostly
reflects the season: its effect drops from +0.23 overall to +0.08 within
months, and it even changes sign between April and October.

Overall the effects are small to moderate (d no larger than 0.51, AUC no higher
than 0.65). Weather changes the odds of a report but cannot separate the two
classes by itself.

## 10. Correlation analysis (training years)

![Base weather correlation](figures/eda/fig12_weather_correlation_train.png)

![All-feature correlation](figures/eda/fig13_feature_correlation_all_train.png)

![Univariate feature AUC](figures/eda/fig14_univariate_feature_auc_train.png)

The temperature and humidity variables move together: `tavg`–`tmax` ρ = 0.96,
`tmin`–`vp` 0.94, `tavg`–`tmin` 0.92 (`tavg` is calculated from `tmin` and
`tmax`). `srad` and `prcp` are negatively related (ρ = −0.51), and `swe` has
correlations of about −0.5 with the temperature variables.

There is a lot of overlap among the 60 features. 147 of the 1,770 feature pairs
have |ρ| ≥ 0.90 (66 of them ≥ 0.95), and 47 of the 60 features are in at least
one such pair. Each `*_roll7` / `*_roll7_sum` pair has ρ = 1.00, the `swe` lags
and rolling means are 0.98–0.99 correlated with `swe`, and `month` and `doy`
are 0.99 correlated.

Looking at each feature on its own (as a description only, not as feature
selection), the short-window temperature features score highest (`tmax` 0.650,
`tmax_roll3` 0.646, `tmax_roll7` 0.645). Precipitation summed over several
days (`prcp_roll7`/`roll14`, AUC 0.43) says more than single-day or lagged
`prcp`. `month` and `doy` look weak on their own because the season has two
peaks, which a straight-line relationship cannot capture.

## 11. What this means for the prediction task

These are points for the modeling work. The dataset, features, target, study
area and splits were not changed.

1. Evaluate with rare-event metrics. With about 0.5% positives, PR-AUC, precision, recall and F1 should be used, and models should be compared against the seasonal-prior baseline.
2. Weather alone can only go so far. No single feature reaches an AUC above 0.65, and a large part of the pattern comes from the calendar (long weekends hold 38% of positives on 6.6% of days) and from location (Gini 0.70). The approved features cover neither directly. Adding day-of-week, holiday or fixed township features would be a separate decision for the team.
3. Expect non-linear effects. The two-peak season, the `srad` curve and weather effects that change by month all point towards tree-based models, or interaction and spline terms if logistic regression is used.
4. Interpret features in groups. Because of the strong correlations, logistic regression coefficients will be unstable and tree importances will be spread across similar features. Grouped or permutation importance by variable family (temperature, moisture, snow, radiation, calendar) will be easier to interpret.
5. Keep year-to-year changes in mind. The positive rate varies a lot between years, so calibration and the threshold picked on the validation years should be checked with that in mind, without looking at the test years.
6. Look at errors per township. Most mistakes will likely come from a handful of busy townships, so the evaluation should include a per-township breakdown.

## 12. Limitations

- Daymet values come from the nearest 1 km grid cell to each township centroid, not from an average over the township. Wind and relative humidity are not available.
- The target is about reported fires, so it depends on detection and reporting effort as well as on actual ignitions. Fire cause is not in the final dataset, so the link to human activity is based on the calendar patterns rather than confirmed with cause codes.
- All results are single-feature or month-by-month descriptive comparisons, not causal or multivariate results.

## Re-running the analysis

```bash
# from the repository root, with the shared data release copied into data/
jupyter nbconvert --to notebook --execute --inplace notebooks/07_exploratory_data_analysis.ipynb
```

We ran it with Python using pandas 3.0, numpy 2.4, matplotlib 3.11, scipy,
scikit-learn and PyYAML. The notebook finds the project root by itself, reads
paths and split years from `config/`, and only writes to `reports/figures/eda/`
and `reports/tables/eda/`.

# Model improvement experiments and the frozen candidate

Date: 2026-11-24. Branch `feature/try-different-models` (not committed).
Code: `scripts/14_model_experiments.py`, `src/wildfirewatch/features/engineered_features.py`,
`src/wildfirewatch/evaluation/ranking.py`, `tests/test_engineered_features.py`.

**The test years (2023–2025) were never read for metrics.** Test rows are dropped
from the panel, and fire reports dated 2023-01-01 or later are dropped, before
any feature is built.

## Summary

* **Frozen candidate: B10, a shallow HistGradientBoosting model on 22 features**
  (calendar, dryness, township history, nearby fire activity), with no class weights.
* **How it should be used:** an alert budget. Each period gets the same total
  number of alerts as 10 per day, but they go to the highest-scoring
  township-days, so busy days get more alerts and quiet days fewer.
* On the five training-period folds it caught **73.4%** of next-day reports with
  that budget. The historical-rate list caught 58.7%, and B10 beat it in **5 of 5** folds.
* On 2021–2022 it caught 68.4% against 63.9% for the historical list. That is +7
  hits, with a 95% interval of −5 to +20, so validation alone does not prove the gain.
* AP went from 0.0076 (old LR) and 0.022 (historical list) to **0.161** on 2021–2022.
  Brier is 0.0044, below the 0.0047 of a constant-rate guess. The probabilities are
  usable: the mean score is 0.0054 against an actual rate of 0.0048.
* **If we must pick exactly 10 townships every day, no model beats the historical
  list.** On 2021–2022 B10 had 5.5 fewer hits (interval −12.5 to +1). The models'
  advantage comes from knowing *which days* are dangerous.

## 1. Audit findings

Facts below were checked against the code and data in this session.

| Item | Status | Detail |
| --- | --- | --- |
| Target | Verified | Rebuilt `reported_next_day` from `reported_datetime` (date of `REPORTED_DATE`) shifted back one day: 0 mismatches over 325,280 rows. |
| Splits | Verified | train 243,960 rows / 1,265 positives; validation 32,528 / 155; test 48,792 / 134. 76 townships, 214 days per season, 2006–2025. |
| Weather panel | Verified | 554,800 rows, 76 townships, 2006–2025, no missing values or duplicates. **Daymet drops 31 December in leap years** (7,300 = 20 × 365 days per township). |
| Original features | Verified | 60 features: 7 Daymet variables, their lags (1, 3, 7) and rolling means/sums (3, 7, 14), plus 4 calendar fields. No township, spatial or fire-history inputs. |
| Weather leakage | Verified none | Lags and rolling windows are per township on the full calendar and end at day `t`. |
| Incident weather | Verified excluded | Fire-report weather fields are dropped by the dataset builder. |
| Average precision, Brier | Verified | scikit-learn `average_precision_score` and `brier_score_loss` on aligned rows. |
| Daily Top-K | Verified | Recall pooled over days, ties scored as the expected random choice, random reference = day positives × K / 76. The new vectorised version matches `audit.daily_prioritization` (tests). |
| Max-F1 threshold | Verified, with a caveat | It searches every distinct score, but it is chosen and reported on the same validation years, which is optimistic. |
| High Brier of old models | Explained | `class_weight=balanced` pushes scores up (balanced LR mean score ≈ 0.5). In these experiments balanced weights raised Brier from 0.005 to 0.09–0.14 without improving ranking. |
| Study-area selection | **Concern** | Townships were chosen on 2006–2020 fire counts, so history features look better inside 2006–2020 cross-validation than they will later. 2021–2022 and the test years do not have this bias. |
| Assumption | Unverified | Day-`t` Daymet weather and day-`t` reports are treated as known at the end of day `t`. Real Daymet data arrives later. This is the existing project definition. |

## 2. Method

**Folds** (expanding window, training years only; 2006 is a burn-in year because history features need an earlier season):

| Fold | Fit | Score | Positives scored |
| --- | --- | --- | ---: |
| 1 | 2007–2010 | 2011–2012 | 186 |
| 2 | 2007–2012 | 2013–2014 | 204 |
| 3 | 2007–2014 | 2015–2016 | 148 |
| 4 | 2007–2016 | 2017–2018 | 186 |
| 5 | 2007–2018 | 2019–2020 | 130 |
| Validation | 2007–2020 | 2021–2022 | 155 |

**New feature groups.** All use information from day `t` or earlier, and tests show
that changing later reports or weather does not change any earlier feature.

| Group | Features | Formula / window | Why |
| --- | --- | --- | --- |
| D: dryness (8) | `vpd_kpa`, `vpd_roll3`, `vpd_roll7` | es(tmax) − vp (Tetens), trailing means | Fuel drying |
| | `dry_run_days` | consecutive days with prcp < 1 mm, ending at `t` | Dry spells |
| | `prcp_sum30`, `prcp_sum60` | trailing totals | Longer-term moisture |
| | `snow_free_days` | consecutive days with swe = 0 (capped at 400) | Exposed fuel after melt |
| | `tmax_anom30` | 3-day minus 30-day mean tmax | Warm spells |
| H: township history (6) | `hist_log_rate_prior_years` | log of the shrunk report-day rate in *earlier years'* seasons, (n + 500·p0)/(N + 500) | Persistent hotspots |
| | `hist_log_prev_season` | log1p report-days in the previous season | Recent level |
| | `hist_log_reports_{365,30,7}d` | log1p report-days in trailing windows ending at `t` | Recent activity |
| | `hist_log_days_since_report` | log1p days since the last report (capped at 1000) | Recency |
| N: nearby activity (4) | `nbr_log_fires_{7,30}d` | fires within 25 km, outside the township | Spatial spread / shared causes |
| | `reg_log_fires_{1,7}d` | fires within 75 km, including the township | How busy the day is regionally |
| C: calendar (4) | `month`, `doy`, `sin_doy`, `cos_doy` | already in the original features | Season |

**Metrics.** AP and Brier over all township-days. Daily Recall@K (pooled).
**Budget recall:** the share of positives caught when alerts equal to 10 × number of days
go to the highest-scoring township-days across the period (ties scored as expected value).

## 3. Results on the training-period folds (mean of 5)

| ID | Model | Features | n | AP | Recall@10 (fixed 10/day) | Budget recall | Budget folds beating history |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| R01 | Historical township rate | – | – | 0.027 | 0.587 | 0.587 | – |
| R02 | Seasonal month rate | – | – | 0.008 | 0.132 | 0.189 | 0/5 |
| A01 | LR, balanced (original setup) | W | 60 | 0.009 | 0.123 | 0.212 | 0/5 |
| A02 | HGB | W | 60 | 0.010 | 0.133 | 0.285 | 0/5 |
| A03 | HGB | W+D | 68 | 0.011 | 0.139 | 0.286 | 0/5 |
| A04 | HGB | W+H | 66 | 0.044 | 0.586 | 0.683 | 4/5 |
| A06 | HGB | W+D+H+N | 78 | 0.051 | 0.577 | 0.695 | 5/5 |
| A08 | HGB | C+D+H+N | 22 | 0.080 | 0.592 | 0.711 | 5/5 |
| B01 | LR | C+H | 10 | 0.048 | 0.597 | 0.644 | 5/5 |
| B02 | LR | C+H+N | 14 | 0.064 | 0.613 | 0.698 | 5/5 |
| B03 | LR | C+D+H | 18 | 0.041 | 0.598 | 0.655 | 4/5 |
| B05 | LR, C = 0.1 | C+D+H+N | 22 | 0.059 | **0.622** | 0.710 | 5/5 |
| B06 | LR, balanced | C+D+H+N | 22 | 0.055 | 0.612 | 0.705 | 5/5 |
| **B10** | **HGB shallow** | **C+D+H+N** | **22** | **0.084** | 0.613 | **0.734** | **5/5** |
| B11 | HGB very shallow | C+D+H+N | 22 | 0.074 | 0.608 | 0.731 | 5/5 |
| B12 | HGB shallow, balanced | C+D+H+N | 22 | 0.071 | 0.608 | 0.718 | 5/5 |
| B13 | HGB shallow, no N | C+D+H | 18 | 0.059 | 0.616 | 0.712 | 5/5 |
| B20 | RF, depth 8, unweighted | C+D+H+N | 22 | 0.071 | 0.619 | 0.718 | 5/5 |
| B21 | RF, balanced subsample | C+D+H+N | 22 | 0.064 | 0.613 | 0.726 | 5/5 |
| B30 | DT, depth 5 | C+D+H+N | 22 | 0.045 | 0.528 | 0.667 | 5/5 |

Full fold-level numbers are in `outputs/experiments/cv_fold_metrics.csv` and
`cv_summary_with_budget.csv`.

What the ablation shows:

1. **Township history is the main gain.** AP rose 4× from A02 to A04, and Recall@10 rose from 0.13 to 0.59.
2. **Nearby activity helps the budget most** (B01 → B02: +0.054), because regional fire activity marks busy days.
3. **Dryness helps a little on top of history and nearby activity** (B02 → B05). On its own (A03) it does nothing.
4. **The 60 original weather features add nothing once these groups are in.** A06 (78 features) scored below A08 (22 features).
5. **Balanced class weights don't help ranking** and inflate Brier from 0.005 to 0.09–0.14. Unweighted models are better.
6. **A single decision tree is clearly worst.** RF, HGB and LR are close to each other.

## 4. Validation (2021–2022, each shortlisted candidate scored once)

The shortlist (B05, B10, B20, one per model family) and the rule were set from the
folds before validation was read. The first rule used fixed-10 Recall@10 as the
primary metric: "B05 is the default; switch only if B05 fails to beat the
historical list while another candidate succeeds."

| ID | AP | Brier | Recall@10 (fixed 10/day) | Budget recall | Budget hits vs history (95% interval) |
| --- | ---: | ---: | ---: | ---: | --- |
| R01 historical | 0.022 | – | 0.639 | 0.639 | – |
| A01 original LR | 0.008 | – | 0.052 | – | – |
| B05 LR | 0.079 | – | 0.613 | 0.677 | +6 (−4 to +18) |
| **B10 HGB** | **0.161** | 0.0044 | 0.603 | 0.684 | +7 (−5 to +20) |
| B20 RF | 0.092 | – | 0.606 | 0.716 | +12 (+2 to +24) |

Intervals come from 5,000 resamples of the 428 validation dates.

**What happened, stated plainly.** With fixed Recall@10 as the primary metric, no
candidate beat the historical list on validation (B05 −4 hits, interval −10 to +3).
I then compared models under the alert budget we had already planned. That
comparison was made **after** seeing the fixed-10 validation result, so it is a
change of primary metric, and it is recorded here for that reason. To limit the
damage, the choice under the new metric uses the **training folds only**: B10 has
the best fold-mean budget recall (0.734) and AP (0.084), and beats the historical
list in every fold. B20 did better than B10 on validation, but choosing it for that
reason would be selection on one validation period. Averaged over all six periods
the two are about equal (0.726 vs 0.718), and B10 is faster, has higher AP and has
well-calibrated scores.

B10 calibration on 2021–2022, by score decile:

| Decile | Mean score | Observed rate | Positives |
| ---: | ---: | ---: | ---: |
| 1–5 | 0.0005–0.0012 | 0.0003–0.0018 | 15 |
| 6–8 | 0.0016–0.0033 | 0.0009–0.0028 | 20 |
| 9 | 0.0073 | 0.0058 | 19 |
| 10 | 0.0355 | 0.0310 | 101 |

The top 10% of township-days by score hold 65% of the 2021–2022 reports.

## 5. Frozen candidate (do not change before the test run)

* **Model:** `HistGradientBoostingClassifier(learning_rate=0.03, max_iter=200, max_leaf_nodes=7,
  min_samples_leaf=500, l2_regularization=10.0, early_stopping=False, class_weight=None, random_state=42)`.
* **Features (22):** `month, doy, sin_doy, cos_doy`, the 8 dryness, 6 history and 4 nearby-activity features above.
* **Training data:** 2007–2020 (2006 burn-in), 227,696 rows, 1,171 positives. It reproduces validation AP 0.1606.
* **Artifact:** `models/experiments/final_candidate_B10.joblib` plus `.json` (SHA-256 inside). Ignored by Git, like other trained models.
* **Ranking strategy:** alert budget = 10 × number of prediction days, given to the highest scores across all township-days.
  Report fixed 10/day Recall@K alongside it.
* **Comparison baselines:** historical township rate (fit on 2007–2020) and the original A01 model.

## 6. Test protocol (not yet run)

1. The team agrees on Section 5 and the primary metric (budget recall) before anyone runs it.
2. Rebuild the engineered features with fire reports through 2025, so that test-day features
   use reports up to day `t`, which is the same definition as in development.
3. Score 2023–2025 **once** with the saved B10 model and the R01 / A01 baselines. Report AP, the PR curve,
   budget recall, Recall@5/10/20, Precision@K, Brier, results per year, and alerts per day.
4. Do not change the model after seeing those numbers.

Script 14 has no test option on purpose. The test run should be a short, separate, reviewed script.

## 7. Limitations

* The gains on validation alone are not significant at 155 positives. The case for B10 rests on five consistent folds plus a validation result in the same direction.
* History features benefit from the study area having been chosen on 2006–2020 fires (Section 1).
* An alert budget sends more alerts on busy days (up to 22 in one day on 2021–2022) and none on 11 quiet days. Whether that is acceptable is an operational decision for the team.
* Townships with no fire history still cannot rise to the top much. Few positives occur there.
* The hyperparameter search was small and documented rather than exhaustive. XGBoost and LightGBM are not installed and were not added.

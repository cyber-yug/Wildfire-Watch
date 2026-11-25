# Dataset and feature-engineering verification

**Author:** Tirth Parmar
**Date:** 2026-11-22
**Data checked:** shared release `release-2026-11-18` (all 285 files match `SHA256SUMS.csv`)
**How to reproduce:** run `notebooks/12_dataset_feature_verification.ipynb`. It saves its findings to `outputs/tables/dataset_feature_verification_findings.csv`.

## 1. What I did and why

I wanted to know whether the final dataset gives the models the right inputs and the right next-day answer. So I rebuilt the expected values from the original source files (the raw wildfire CSV with `REPORTED_DATE`, the township polygons and the raw Daymet extracts) and compared them with `township_day_dataset.parquet`. I did not reuse the builder's own functions to produce the expected values.

The test years were used only to count rows and positives. I did not train or score any model.

**Result: 56 checks passed, 0 failed, and 5 items are for information only.** I found no data leakage and no label or feature errors.

## 2. Results, step by step

### Step 1: Geography

| Check | Expected | What I found |
| --- | --- | --- |
| Township IDs in the dataset vs the approved list | 0 missing, 0 extra | 0 missing, 0 extra (76 unique 6-character IDs) |
| My own point-in-polygon join of all 27,828 fires vs the team's assignment | 0 differences | 0 differences |
| Fires that match no township | 3 | 3 |
| 8 assigned fires traced back to their coordinates and polygon | 8 of 8 inside | 8 of 8 inside |

The three unmatched fires were left unmatched rather than moved to the nearest township. They are all very close to a polygon edge, but none is next to a township in the study area, so they cannot change any label.

| Fire | Nearest township | Distance | In the study area? |
| --- | --- | --- | --- |
| 2007-CWF172 | 008055 | 467 m | No |
| 2009-LWF134 | 081014 | 303 m | No |
| 2009-CWF153 | 019085 | 133 m | No |

### Step 2: Next-day labels (all 325,280 rows)

I rebuilt every label from the raw `REPORTED_DATE`. A township-day *t* is positive if at least one fire was reported in that township on day *t* + 1.

| Check | Expected | What I found |
| --- | --- | --- |
| Rows where my label differs from `reported_next_day` | 0 | 0 (no missing positives, no extra positives) |
| `n_reports_next_day` vs my fire counts | 0 differences | 0 differences |
| Positive rows where `report_date` is `date` + 1 day | all of them | all of them |
| Township-days with several reports counted as one positive | 331 of 331 | 331 of 331 (the largest had 19 reports) |
| October 31 positives vs November 1 reports | 5 = 5 | 5 = 5 |
| Report-days (1,704) = panel positives (1,554) + report-days with no panel row (150) | equal | equal |

The 150 report-days without a panel row are expected. Four were filed on April 1, which would need a March 31 row. The other 146 were filed between November 2 and March, outside the April to October season.

### Step 3: Weather features

| Check | Expected | What I found |
| --- | --- | --- |
| Processed weather vs the 76 raw Daymet extracts | identical | identical (554,800 rows, largest difference 0) |
| `tavg` = (tmin + tmax) / 2 | exact | exact |
| 56 weather columns (7 base + 49 lag and rolling) recomputed | no mismatches | 0 mismatches, largest difference 1.8e-12 |
| Missing values in the 60 predictors | 0 | 0 |
| April 1 worked example (9 features, calculated by hand from raw Daymet) | 9 of 9 | 9 of 9 |

In the worked example (prediction date 2015-04-01), the lag and rolling values for April 1 use real March weather. That works because the lags are calculated over the full calendar and the April to October filter is applied afterwards.

### Step 4: What reaches the model

| Check | What I found |
| --- | --- |
| Predictors listed in `feature_columns.csv` | 60, no duplicates, all numeric, none constant |
| Label, identity, report-date or split columns among the predictors | none |
| Incident-time weather, fire size, cause or coordinates among the predictors or anywhere in the dataset | none |
| Columns that are not predictors | 8: `TRM`, `date`, `year`, `week`, `report_date`, `n_reports_next_day`, `reported_next_day`, `split` |
| Feature lists stored in the saved baseline, logistic regression, decision tree and random forest | identical to the 60 approved features, in the same order |
| Same-day weather columns vs the raw weather for that date | 0 differences |

One assumption is worth stating in the main report. The features use weather up to the **end of day *t*** (including day *t*) to predict reports on day *t* + 1. This is an end-of-day setup.

### Step 5: Splits

| Split | Years | Rows | Positives | Rate | Matches expected? |
| --- | --- | --- | --- | --- | --- |
| Train | 2006-2020 | 243,960 | 1,265 | 0.519% | Yes |
| Validation | 2021-2022 | 32,528 | 155 | 0.477% | Yes |
| Test | 2023-2025 | 48,792 | 134 | 0.275% | Yes |
| Total | 2006-2025 | 325,280 | 1,554 | 0.478% | Yes |

The `split` column agrees with the year boundaries on every row, and the splits do not overlap in time. The grid is complete: 76 townships × 214 days × 20 years.

## 3. Things to note and recommendations

1. **Join key.** `FIRE_NUMBER` alone is not unique, because the same codes repeat every year (25,280 duplicates). Fires must be identified by `YEAR` + `FIRE_NUMBER`, which the team's `fire_id` already does. Joining on `FIRE_NUMBER` alone would be wrong.
2. **The 1,266 vs 1,265 positive count.** `docs/study_area.md` gives 1,266 training positives by report date, while the panel has 1,265. The gap is fully explained: 1,266 − 4 (April 1 reports, which have no March 31 row) + 3 (November 1 reports, which label October 31) = 1,265. The report should say this so the two numbers don't look inconsistent.
3. **Off-season reports.** 146 report-days from November 2 to March are never predicted. That is a deliberate scope choice for a fire-season model, and the report should list it as a limitation.
4. **Daymet calendar.** Daymet has no December 31 in leap years (2008, 2012, 2016, 2020, 2024), so each township has 7,300 days of weather instead of 7,305. The builder's lags count rows rather than dates, which would be wrong across that gap. The gaps only affect January windows, never April to October prediction rows, and my date-based recalculation matched the stored features exactly.
5. **What this check cannot cover.** I used the same township polygons and Daymet extracts the team used. I verified the code and the joins independently, but not the original downloads from Alberta Open Data or Daymet.
6. **Weather resolution.** Weather comes from the nearest 1 km Daymet cell to each township centroid, not from a township average. This belongs in the limitations.
7. **Distribution shift.** The positive rate falls from 0.52% in training to 0.275% in testing. Test precision will probably look lower even for a model that is just as good.
8. **Overlapping calendar features.** `month`, `doy`, `sin_doy` and `cos_doy` carry similar information. This is not a leakage problem.
9. **A possible improvement, not a defect.** The EDA shows long weekends have about 12.7 times the positive rate of Tuesday to Friday. Whether day *t* + 1 is a weekday or a holiday is known at the end of day *t*, so adding it would not be leakage. It would need a rebuilt feature list and re-validation on 2021-2022 only.

## 4. Conclusion

The final dataset follows the agreed method. Every one of the 325,280 labels matches a rebuild from the raw `REPORTED_DATE`, all 56 weather columns match an independent recalculation, the predictors contain no label, report, incident or fire-attribute columns, and the splits match the validated counts. I found no leakage and no discrepancies. The points in Section 3 are documentation notes plus one optional improvement.

# WildfireWatch: Next-Day Wildfire Report Risk for Alberta Foothill Townships

ENSF 611 Group Project, Fall 2026

<!-- TODO: confirm group member names and how many are officially in the group (the course allows 1–4) -->
**Group members:** Gautam Patel, Hyunseong Jeon, Tirth Parmar, Yug Patel <!-- TODO: chyee? -->

## Links

| | |
| --- | --- |
| GitHub repository | https://github.com/cyber-yug/Wildfire-Watch (branch `dev`) |
| Video presentation | TODO: add link after recording |
| Dataset | `WildfireWatch-Shared-Data.zip` in this submission folder. TODO: add OneDrive link if the zip is too large for D2L |
| Final test results | `reports/final_test/run_1/` in the repository |

## Task distribution

<!-- TODO: each member please check your row. This draft is based on the git history. -->

| Member | Main contributions |
| --- | --- |
| Gautam Patel | Project structure and Python package; data pipeline (wildfire cleaning, township join, study area, Daymet download, township-day dataset, scripts 01–09); trained the original models; new features and model experiments that produced B10 (script 15); fixed alert cutoff |
| Hyunseong Jeon | Validation audit and daily ranking review (scripts 11–12); historical + weather blend and alert budget (scripts 13–14); Brier / class-weight analysis; final evaluation script with test lock and the single test run (script 16); model interpretation (script 17) |
| Tirth Parmar | Independent dataset and feature verification (notebook 12, `docs/dataset_verification.md`) |
| Yug Patel | Repository setup; exploratory data analysis of the township-day dataset (notebook 07); documentation and code comments |
| chyee <!-- TODO: full name --> | Validation risk maps, township ranking and daily outcome slider |
| Everyone | Proposal, video presentation, demo |

---

## 1. Problem and client

<!-- TODO: use the client named in our proposal -->
**Client:** a provincial wildfire operations team (made up for this project) that
has to decide each day where to send limited patrols and detection resources.

**Question:** for each township in the study area, how likely is it that a new
wildfire is reported there **tomorrow**? The client can only act on a short list,
so we treat the output as a daily alert list of about 10 townships out of 76.

## 2. Dataset

Three public sources, joined into one table with one row per township per day:

| Source | What we used |
| --- | --- |
| Government of Alberta historical wildfire data, 2006–2025 | Fire locations and `REPORTED_DATE` (the label) |
| Alberta Township System (ATS) polygons | The spatial unit (township, about 9.7 × 9.7 km) |
| NASA Daymet V4 R1 daily weather, 1 km grid | Temperature, precipitation, humidity, radiation, snow, day length at each township centre |

- **Study area:** 76 neighbouring townships in the southern Alberta foothills. We
  chose them with 2006–2020 fires only, so later years did not influence the choice.
- **Rows:** 76 townships × 214 fire-season days (April–October) × 20 years = 325,280.
- **Label:** 1 if at least one wildfire is reported in the township the next day.
  Only **0.3–0.5%** of rows are positive: 1,265 in training, 155 in validation and
  134 in test.
- **Split by time:** train 2006–2020 (243,960 rows), validation 2021–2022 (32,528),
  test 2023–2025 (48,792). A random split would leak information between
  neighbouring days, so we did not use one.

## 3. Pipeline

```
Wildfire CSV ──clean──► join to township polygons ──► choose study area (2006–2020 only)
                                                              │
Daymet API ──download at township centres──► daily weather ──┤
                                                              ▼
                              township-day dataset (label = report tomorrow)
                                                              │
                 ┌────────────────────────────────────────────┴───────────────┐
                 ▼                                                            ▼
  original models (scripts 08–09)                          experiments (script 15)
  60 weather + calendar features                           22 features incl. history
  baseline, LR, DT, RF                                     time-based CV → B10
                 └────────────────────────────┬───────────────────────────────┘
                                              ▼
                  final evaluation, run once on 2023–2025 (script 16)
```

The code is a Python package (`src/wildfirewatch/`) with numbered scripts for
each stage, notebooks that show the same stages with figures, and 188 unit tests.
The tests check, for example, that no feature uses information from a later day.

**Leakage checks we built in:**
- Every lag and rolling feature only uses days up to *t*.
- History features for a year only use earlier years.
- Weather recorded at the fire itself (on the incident report) is never used.
- Scalers and models are fitted on training years only.
- The test years were scored once, by a script that writes a lock file and
  refuses to run again without a written reason.

## 4. Models: choices and justification

### 4.1 Original models (from the proposal)

| Model | Why we chose it |
| --- | --- |
| Seasonal baseline (fire rate per month) | Any model must beat "fires happen in summer" |
| Logistic regression (scaled, L2) | Linear and easy to explain; a reference point |
| Decision tree (depth-limited) | Non-linear, readable rules such as "max temperature > 13.7 °C" |
| Random forest (balanced class weights) | Non-linear, handles correlated weather features, usually strong on tabular data |

All three used 60 features: 7 Daymet variables with their 1-, 3- and 7-day lags
and 3-, 7- and 14-day rolling values, plus calendar fields. Because positives are
so rare, we used `class_weight='balanced'` and chose thresholds by maximum F1 on
the validation years.

### 4.2 What validation showed

On 2021–2022 the original models were weak:

| Validation 2021–2022 | AP | ROC-AUC | Recall with Top 10 per day |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.008 | 0.67 | 5.2% |
| Decision tree | 0.012 | 0.66 | 12.9% |
| Random forest | 0.008 | 0.67 | 12.3% |
| Seasonal baseline | 0.007 | 0.63 | 13.2% (same as random) |
| **Historical list** (townships ranked by past fire rate) | 0.022 | 0.82 | **63.9%** |

We investigated why (`docs/validation_audit.md`):

1. **Weather can tell which days are risky, but not which townships.** All 76
   townships are close together, so they share almost the same weather on a given
   day. At the day level the models did have a signal (AP 0.31–0.36 against a base
   rate of 0.20). At the township level they had almost none.
2. **Where fires happen is very stable.** A simple list of the townships with the
   most past fires caught about 5× more reports than the best weather model.
3. **Balanced class weights pushed scores far too high.** The average LR score
   was about 0.5 for a 0.5% event. This doesn't hurt ranking, but the scores
   can't be read as probabilities, and it explains their high Brier scores.
4. The random forest overfit badly (training AP 0.79 against validation AP 0.008).

### 4.3 The final model: B10

We added three feature groups, each using only information up to day *t*:

- **Township history (6 features):** past fire rate (shrunk toward the average
  for townships with few fires), last season's count, recent reports, days since
  the last report
- **Nearby fires (4):** fires within 25 km and 75 km in the last 1, 7 and 30 days
- **Dryness (8):** vapour pressure deficit, dry-spell length, 30/60-day rain,
  days since snow melt, warm-spell anomaly

We tested 20 combinations of models and features with **time-based
cross-validation on the training years only** (5 folds, each training on all
earlier years and scoring the next two). The winner, **B10**, is a shallow
`HistGradientBoostingClassifier` on 22 features (calendar, dryness, history,
nearby fires) with **no class weights**, so its scores stay close to real
probabilities. It beat the historical list in all 5 folds.

**How it's used:** B10 sends an alert whenever its score is at least **0.00722**.
This cutoff was set in advance on 2018–2020 to give about 10 alerts a day on
average. Busy days therefore get more alerts and quiet days fewer.

Cross-validation also covered LR, a decision tree and a random forest on the
same 22 features. All of them improved a lot over the weather-only versions
(fold AP 0.045–0.071 against 0.009). This shows that the features mattered more
than the choice of model.

## 5. How we evaluated

- **Accuracy is not useful here.** Predicting "no fire" every time is 99.7%
  accurate. We report it only in the confusion table.
- **Main measure: reports caught (recall) for a fixed number of alerts**,
  compared with the historical list given the **same number of alerts**. This
  matches the client's question: "If I can check about 10 townships a day, how
  many fires do I catch?"
- **Is the difference real?** We resampled days 5,000 times (paired bootstrap)
  to get a 95% interval for the difference in reports caught.
- **Also reported:** average precision (AP), ROC-AUC, Brier score, precision,
  recall and F1, and the confusion matrix.

## 6. Results on the test years (2023–2025, scored once)

**Main result.** B10 sent **9.6 alerts a day** and caught **79 of 134 reports (59.0%)**.
The historical list with the same number of alerts caught 72.2 (53.9%).

| | Reports caught | Difference vs list | 95% interval |
| --- | ---: | ---: | ---: |
| B10 with fixed cutoff (9.6 alerts/day) | 79 / 134 | **+6.8** | −1.7 to +15.7 |
| B10, exactly 10 per day | 73 / 134 | −1.0 | −8 to +6 |

**All models on the test years:**

| Model | AP | ROC-AUC | Recall, Top 10/day |
| --- | ---: | ---: | ---: |
| **B10** | **0.038** | **0.85** | 54.5% |
| Historical list | 0.010 | 0.81 | 55.2% |
| Random forest | 0.019 | 0.73 | 16.4% |
| Logistic regression | 0.006 | 0.67 | 17.9% |
| Decision tree | 0.006 | 0.64 | 15.1% |
| Seasonal baseline | 0.004 | 0.60 | 13.2% |
| Random choice | 0.003 | 0.50 | 13.2% |

<!-- TODO: insert reports/final_test/run_1/pr_roc_curves.png -->

**By year** (B10 vs list with the same alerts): 2023, 41 vs 36.3; 2024, 19 vs
20.6; 2025, 19 vs 15.3. The list's alerts are matched over the whole period,
not per year, so only the overall number is a fair comparison.

**Confusion matrix for B10 at the alert cutoff:** 79 true positives, 6,109 false
alarms, 55 missed and 42,549 true negatives. Precision is 1.3%: about 1 alert in
78 is followed by a report the next day. The historical list has the same
precision for the same number of alerts. This is what you'd expect for a 0.3% event.

## 7. Interpretation: are the results good enough?

**What holds up:**
- The validation result held up on the test years: +7.3 reports ahead in
  validation, +6.8 in test, and ahead in all 5 cross-validation folds.
- B10's AP is about 4× the historical list's and 14× random.
- B10 is the only model whose probabilities are about right. Its Brier score
  (0.00271) is slightly better than always predicting the average rate (0.00275).

**What doesn't:**
- The test gain is **not statistically clear**. With only 134 reports, the 95%
  interval includes zero. Only 24 test days had any difference in hits.
- When forced to send exactly 10 alerts a day, B10 is **tied** with the list.
  Its advantage comes from deciding **how many** alerts to send on each day,
  more on busy days and fewer on quiet ones. The historical list already
  knows **where** fires happen.
- B10's AP fell from 0.162 on validation to 0.038 on test. Fewer reports in the
  test years explain only part of this. If we remove validation reports at random
  until the rate matches the test years, AP only falls to about 0.116. By year,
  2022 had 64 reports and AP 0.222, and 2023 had 54 reports and AP 0.049. B10 is
  still about 4× the list (about 7× on validation), but the top of its ranking
  was weaker in the test years.
- The original weather-only models are **not good enough** for this client. They
  were only slightly better than random at choosing townships.

**What the models rely on** (`docs/model_interpretation.md`): shuffling B10's
township-history features drops the reports caught on validation from 110 to
about 36. Shuffling any other group changes it by only a few reports. The
original models mostly learned the season and temperature.

**For the client:** B10 is a reasonable daily watch list. It catches about 6 in
10 next-day reports with about 10 alerts a day, and its scores are usable as
probabilities. However, a simple list of high-history townships does almost as
well. The honest advice is that most of the value comes from fire history, and
weather helps decide which days need more attention.

## 8. Changes from the proposal

| Proposal | What we did | Why |
| --- | --- | --- |
| LR, DT and RF on weather features | Kept and evaluated all three on the test years. Added B10 (gradient boosting) as the final model | The weather-only models couldn't choose townships, so we needed history and nearby-fire features |
| Weather features only | Added township history, nearby fires and dryness | Validation showed location matters more than weather |
| Threshold by maximum F1 | Fixed alert cutoff of about 10 alerts/day | The client needs a manageable daily list, not the best F1. We still report F1 |
| Main metric AP / F1 | Reports caught vs the historical list at the same number of alerts | Matches the client's decision. **We chose this metric after seeing the first validation results** and say so openly. The test was run only after it was fixed |
| Balanced class weights | No class weights for B10 | Balanced weights made the scores unusable as probabilities without improving ranking |

## 9. Limitations

- **Daymet weather is published months later**, so B10 can't be used for a real
  tomorrow without switching to a live weather source and checking it again.
- The label is *reported* fires, not fires that start. Delays in reporting count as misses.
- The study area is 76 foothill townships. The results may not transfer to the
  boreal forest or grasslands.
- The study area was chosen from 2006–2020 fire counts, which makes history
  features look slightly better in cross-validation on those years. Validation
  and test years don't have this bias.
- With 134 test reports, small differences between models can't be told apart.

## 10. References

- Government of Alberta. *Historical wildfire data: 2006–2025.* Alberta Wildfire. TODO: dataset link from proposal.
- Thornton, M.M., Shrestha, R., Wei, Y., Thornton, P.E., Kao, S-C., and Wilson,
  B.E. (2022). *Daymet: Daily Surface Weather Data on a 1-km Grid for North
  America, Version 4 R1.* ORNL DAAC. https://doi.org/10.3334/ORNLDAAC/2129
- Government of Alberta. Alberta Township System (ATS) polygons.
  https://geospatial.alberta.ca/mimas/rest/services/
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python.
  *Journal of Machine Learning Research* 12, 2825–2830.

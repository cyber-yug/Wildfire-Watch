# Validation review

I recalculated the results from the saved predictions. The numbers matched, but the daily rankings were weak. A simple ranking based on past reports did much better in this validation period.

## What I checked

- All models used the same 32,528 validation rows, covering 76 townships and 428 dates. There were 155 positive township-days.
- Next-day labels matched the township-assigned report records. I did not redo the spatial assignment.
- AP, Brier and max-F1 results matched separate calculations. Saved scores also matched the trained models within a tolerance of 1e-12.
- Changgun's daily Recall@5/10/20 and random comparison matched my calculations. I checked commit `d8135d8`.

A positive means at least one report in a township on the next day. Prediction dates cover April–October in 2021 and 2022, so the target dates run April 2–November 1 each year.

The test set was not evaluated. No models were retrained. All 111 tests passed.

## Why the Brier scores are high

Only 0.477% of validation rows are positive, but average scores are 32.38% for DT, 52.80% for LR and 18.86% for RF. All three use `class_weight='balanced'`.

**Update: the weighting explains it.** Balanced weights train a model as if half the rows were reports. I undid that by multiplying each score's odds by the training report rate (0.519%), without retraining. For a decision tree leaf this is exact. After that, Brier dropped to about the same level as always predicting the training rate:

| Model | Brier | Brier after undoing the weighting | Always predicting 0.519% |
| --- | ---: | ---: | ---: |
| Decision tree | 0.2063 | 0.00477 | 0.00474 |
| Logistic regression | 0.3134 | 0.00477 | 0.00474 |
| Random forest | 0.0567 | 0.00475 | 0.00474 |

So the high Brier comes from the weighting, and once it's removed the scores don't carry more probability information than the base rate. The scores are fine for ranking, but we shouldn't present them as probabilities. This is in `brier_prior_corrected.csv` and `reliability_prior_corrected.csv` from `scripts/11_audit_validation.py`.

Most squared error comes from the many rows with no report. The models often give them high scores. The baseline's Brier is lower, but it also gives actual positives very low scores. A lower Brier alone does not mean a better daily ranking.

## Choosing ten townships per day

| Ranking | Precision@10 | Recall@10 |
| --- | ---: | ---: |
| Random expectation / seasonal baseline | 0.477% | 13.16% |
| Decision Tree | 0.466% | 12.86% |
| Logistic Regression | 0.187% | 5.16% |
| Random Forest | 0.444% | 12.26% |
| Past township report rate | 2.313% | 63.87% |

The past-rate ranking uses only 2006–2020 data. It caught 99 of 155 positives in 4,280 selections. Its recall was 56.04% in 2021 and 75.00% in 2022, so it led in both years. Its precision is still low.

Precision includes days with no reports. Recall uses all positives. Ties use the expected result of random selection among tied townships. DT had ties at the Top-10 cutoff on 406 of 428 days. The seasonal baseline ties every township each day, so its daily result is random in expectation.

The CSV includes Precision and Recall at 5, 10 and 20. DT and RF were slightly above random at 20. We still need to check whether that small difference is reliable.

## What the extra comparisons showed

- **Overall AP can hide weak regional ranking.** Giving every township the same mean score for its date did not reduce AP for LR or RF. This is why daily Top-K results matter alongside overall AP.
- **Changing the selection lost more than it gained.** RF caught 9 positives outside the past-rate selection but missed 89 that it would have caught. This does not isolate weather's effect.
- **Past reports do not cover everything.** The past-rate Top-10 missed both validation positives in townships with no training reports. RF caught one. Two cases are too few for a strong conclusion.
- **Selections can repeat for a long time.** The longest run at one township with no next-day report was 54 days for LR, 23 for RF and 167 for the past-rate ranking. Winter gaps break runs.

## One thing to update in the map

The supplied map's dates, townships and scores match within its score rounding. DT's displayed Top-10 recall is 13.55% rather than 12.86% because the map makes a specific choice among ties.

The max-F1 view shows 16 extra LR alerts and 22 extra RF alerts, all negative cases. They match cutoffs of 0.84 and 0.43, suggesting an earlier threshold run. We should regenerate the map from the current predictions before presenting it with the confusion matrices.

## Ideas to discuss

1. Start with past regional priority and test when weather gives a good reason to change it. Count what those changes gain and lose.
2. Check how to cover places with little or no report history. A fixed historical list can miss them.
3. Separate a region that stays high priority from a new daily warning. Repeated selections may have different costs depending on how the tool is used.
4. Use the same prediction file for the map and evaluation, and label the selection rule clearly.

These ideas have not been tested. The models use weather and calendar features without explicit township history. If we add history, it must come from earlier records to avoid leaking labels.

Threshold selection and evaluation used the same validation set, so the results may be optimistic. These extra analyses also used that set. Keep 2023–2025 for the final evaluation after model selection.

## Run the review

From the project folder with the `wildfirewatch` environment active:

```bash
python scripts/11_audit_validation.py
python scripts/12_review_prioritization.py
```

To check the saved map, add `--map-html "path/to/map.html"` to the second command.

Results are saved in `outputs/validation_audit/` and `outputs/priority_review/`. These include the full tables, positive cases, graph and input-file hashes. Outputs are ignored by Git, so share the figures and CSVs separately.

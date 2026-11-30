# Final evaluation (run once on the test years)

Section 6 of `docs/model_experiments.md` asks for a short, separate script for the test run, so I made `scripts/16_final_evaluation.py`. It scores B10 with its fixed cutoff, the historical list and the older models in one run. The test years can only be looked at once, so anything we might need for the report has to come out of that one run.

I have not run the test mode.

## What is fixed before the test

| What | Value |
| --- | --- |
| Model | B10 fitted on 2007–2017 |
| Cutoff | 0.007222, from 10 alerts per day on 2018–2020 |
| Rule | alert when score >= cutoff, and count how many alerts that is |
| Main result | hits against the historical list with the same number of alerts |
| Historical list | 2007–2020, as agreed, and also up to the year before scoring |
| Thresholds for F1 | chosen on 2021–2022 |

The script builds B10 again from the recipe in script 15 and works out the cutoff again. If it isn't 0.007222, it stops. With `--saved-model` it uses a saved file instead, and stops if its scores are different. I tried it with the 2007–2020 version and it was refused.

**`models/experiments/final_candidate_B10.joblib` is the 2007-2020 refit, so it is not the model we test.** It comes from `--freeze B10` in script 15, and the json next to it says the same years. The tested model is B10 fitted on 2007-2017.

## How the test years are protected

- **The default is a dry run on 2021–2022**, using the same code.
- **The test needs two flags**, `--mode test --confirm-final-test`.
- **A lock file is written before scoring** (`models/experiments/final_test_lock.json`). Another run needs `--rerun-reason`, and goes to its own folder so the first result stays. Outputs aren't in git but this file can be, so whoever runs the test should commit it and share the `run_1` folder.
- **It stops if anything in `src`, `scripts`, `config` or `models/trained` isn't committed**, new files included. That way the commit saved with the result is really the code that ran.
- **It stops if rows are missing**, or if adding 2023–2025 changes any B10 feature of earlier years.

`scripts/09_evaluate_models.py --evaluate-test` has none of this, so please don't use it for the test.

## How I checked it

1. **Dry run.** It gives the same result as Section 4b: 11.57 alerts per day, 110 hits (71.0%), +7.3 against the historical list with the same alerts (−1.7 to +16.6). All 32,528 scores and alerts are the same as script 15's. The decision tree also matches the old validation result (AP 0.0116, 26 true positives), and the corrected Brier matches the audit (random forest 0.00475). Three dry runs in a row gave the same result tables.
2. **Rehearsal of the test mode with fake data.** I replaced the 2023–2025 labels with random ones and the fire reports with shifted older ones. It ran to the end. The lock, the second-run rule and the uncommitted-file check all worked. Those numbers mean nothing and I didn't keep them.
3. **Unit tests** for the cutoff check, the lock, the feature check and the flags.

## Two things I found while making it

**The model version matters if we pick exactly 10 per day.** Section 5 leaves open whether to use the 2007–2017 model or the 2007–2020 refit. With the fixed cutoff they are basically tied. With 10 per day, the 2007–2017 model is worse:

| | 2007–2017 style | Refit on all training years | Historical list |
| --- | ---: | ---: | ---: |
| Fixed cutoff, hits in folds 2–5 | 490 | 488 | – |
| Alerts per day in folds 2–5 | 10.4 | 9.9 | – |
| 10 per day, hits in folds 2–5 | 381 | 415 | 396 |
| Mean AP in folds 2–5 | 0.072 | 0.090 | – |
| Fixed cutoff, 2021–2022 | 110 | 111 | – |
| 10 per day, 2021–2022 | 90 | 93.5 | 99 |

The early folds exaggerate this, because dropping three years out of six costs more than three out of fourteen. On 2021–2022 the two are close. But the 2007–2017 model with 10 per day is below the historical list there: −9 hits (−16 to −2). Section 4 says −5.5 for the refit.

The fixed cutoff is our main result, so this doesn't change the plan. We keep the 2007-2017 model. The cutoff was set on that model's scores for 2018-2020, which it had not seen, and the refit has no unseen years to set a cutoff of its own. We report the 10 per day comparison against the list as it comes out.

**A historical list up to 2022 is the same list.** I was worried that a 2007–2020 list would be too old for 2023–2025. It isn't: the top 20 townships are the same with or without 2021–2022. I kept both in the output, but they only differ if we send more than 20 alerts per day.

## What it writes

In `outputs/final_evaluation/validation/` or `test/run_1/`:

- `alerts.csv`: alerts per day, hits, missed reports, recall and precision, overall and per year (the main result)
- `noise_check.csv`: net hits against the historical list with a 95% interval
- `scores.csv`: AP, ROC-AUC, Brier and corrected Brier for B10, A01, LR, DT, RF, the seasonal baseline and the list. The correction uses the report rate of the years each model was fitted on
- `confusion.csv`: precision, recall, F1 and the confusion matrix. B10 is shown at the alert cutoff and at max F1
- `daily_topk.csv`: Precision/Recall@5, 10 and 20, overall and per year
- `pr_roc_curves.png` and `predictions.parquet` (every score, for maps and interpretation later)
- `manifest.json`: settings, commit, package versions and file hashes

LR, DT and RF aren't in the Section 6 list. I added them because our proposal compares those three, and scoring them later would mean using the test years again.

## How to read the test results

- Reports are rarer in the test years (0.275% against 0.477%), so precision will be lower even if the model is just as good.
- The number of alerts won't be exactly 10 per day. It was 8.1 to 12.4 in earlier periods.
- The per-year rows show where the alerts and hits fall. The historical list gets the same number of alerts over the whole period, not in each year, so only the overall row is a like-for-like comparison.
- F1 at max F1 and F1 at the alert cutoff answer different questions. The cutoff is meant to catch reports, so its precision is about 2%.
- In the dry run, the max F1 thresholds are chosen and scored on the same years, so those rows are optimistic.
- There are only 134 positives. An interval that includes zero means we can't call it a real gain.
- Whatever comes out, we report it. If we fix a bug afterwards, we say what and why.

## Run it

Dry run, any time:

```bash
python scripts/16_final_evaluation.py
```

The real test, once, after everyone agrees:

```bash
python scripts/16_final_evaluation.py --mode test --confirm-final-test
```

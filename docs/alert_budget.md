# Historical risk decides where, the forecast decides how many

The hybrid ranking test showed that the weather models don't help decide *which* townships to watch. But their overall AP is still above random, so they must know something about *which days* are risky. So I tried a different split of jobs: the historical township rate decides where to send alerts, and the model decides how many alerts each day gets.

In short, it helped. With the same total number of alerts as the fixed list (10 per day on average), recall went from 63.9% to 69.7% with the random forest, 68.4% with the decision tree and 66.5% with logistic regression. The intervals still include zero, so this isn't proven, but it's the first time the weather models added something on top of the historical list. The cost is that some days get no alerts at all.

## What I did

**1. A quick check first.** I multiplied each township's past rate by the random forest's average score for that day, then took the top 4,280 township-days over the whole period (the same total as 10 per day). Recall went from 63.9% to 69.7%. That was only one try on validation, so I didn't want to report it as is.

**2. Same setup as the hybrid test.** I added a weight (beta) for how much the day risk matters. Beta 0 gives exactly the fixed historical list. I fit temporary models on 2006–2017, chose beta on 2018–2020, and only then applied it to 2021–2022 once.

**3. A calendar-only control.** Part of the gain could just be "send more alerts in summer". So I also used the seasonal baseline (monthly rates, no weather) as a day-risk source. If weather adds something, it should beat this.

**4. Checks for noise and for how uneven the days get.** I used the same paired date resampling as before, and I counted the minimum, median and maximum alerts per day and the number of days with no alerts.

**5. A small fix to the figure.** My first version left half the daily chart empty for the winter months, so I put the fire-season days side by side. All tests passed after the changes.

## How it works

For township *i* on date *t*:

```text
score = log(historical rate_i) + beta × log(day risk_t)
```

Day risk is the average model score across the 76 townships on that date. Then the highest scores over the whole period are selected until the total budget is used up. Busy-looking days get more alerts and quiet days get fewer. With beta 0, every day looks the same, so it's the fixed list again.

## Results

### Choosing beta (2018–2020, 201 positives)

| Day-risk source | Chosen beta | Hits | Fixed list |
| --- | ---: | ---: | ---: |
| Calendar only (seasonal baseline) | 1.5 | 142 | 119 |
| Logistic regression | 2.0 | 144 | 119 |
| Decision tree | 0.5 | 140 | 119 |
| Random forest | 1.0 | 142 | 119 |

In the choosing years, every source gained about 21–25 cases, including the calendar-only one. So in those years, most of the gain came from the season.

### Validation (2021–2022, 155 positives, 4,280 alerts in total)

| Ranking | Recall | Gained | Lost | Net (95% interval) | Days with no alerts | Most alerts in a day |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Fixed historical list | 63.9% | – | – | – | 0 | 10 |
| History × calendar only | 63.9% | 10 | 10 | 0 (−10 to +10) | 62 | 19 |
| History × LR day risk | 66.5% | 10 | 6 | +4 (−4 to +12) | 40 | 19 |
| History × DT day risk | 68.4% | 14 | 7 | +7 (−4 to +19) | 40 | 16 |
| History × RF day risk | 69.7% | 16 | 7 | +9 (−2 to +21) | 27 | 19 |

- In 2021–2022, the calendar-only version gained nothing at this budget, but the weather versions gained 4–9 cases. So here, weather seems to add something beyond the season.
- The random forest version was better in 95% of the resamples. That's close, but the interval still includes a small loss.

### Other budgets

| Ranking | 5 per day | 10 per day | 20 per day |
| --- | ---: | ---: | ---: |
| Fixed historical list | 38.7% | 63.9% | 78.7% |
| History × calendar only | 49.5% | 63.9% | 77.4% |
| History × LR day risk | 47.1% | 66.5% | 81.9% |
| History × DT day risk | 49.7% | 68.4% | 81.9% |
| History × RF day risk | 47.7% | 69.7% | 80.6% |

With a small budget (5 per day), every flexible version gained a lot, about 13–17 cases, and the calendar-only one did just as well. When alerts are scarce, simply moving them to the busy season helps the most. Beta was only chosen for 10 per day, so these other columns are for reference.

### No-history townships and repeated selections

- All versions caught 0 of the 2 positives in townships with no training reports. Moving alerts between days doesn't change *where* they go, so it can't fix this.
- The flexible versions pick 16–19 different townships instead of 10, and the longest run with no report drops from 167 days to 55–95 days for the weather versions.

## What this means

1. The weather models do have a use: deciding how many places to watch each day, not which places.
2. How much of that is weather and how much is season isn't clear yet. Season explained most of the gain in 2018–2020 and at small budgets, while weather added something at 10 per day in 2021–2022.
3. A day with no alerts may not be acceptable in practice. If the team likes this idea, the next thing to test is a minimum number of alerts per day (for example 5), with the rest following the forecast.

## Where this is weak

- The 2018–2020 gains were chosen on those same years, so only the 2021–2022 numbers are a fair check.
- 155 positives is small. None of the intervals rule out zero.
- I only tried one form (multiplying the township rate by the day risk). Other forms might do better or worse.
- It picks the highest scores after seeing the whole period, which we couldn't do day by day in real life. Gautam pointed this out. Section 4b of `docs/model_experiments.md` uses a fixed cutoff instead.
- I didn't use the test years.

## Run it

From the project folder with the `wildfirewatch` environment active (about 30 seconds):

```bash
python scripts/14_alert_budget.py
```

Results go to `outputs/alert_budget/`: the chosen beta, both curves, the summary, gains and losses, the noise check, alerts per day, townships, `alert_budget.png` and a manifest. Outputs are ignored by Git, so I'll share the figure separately.

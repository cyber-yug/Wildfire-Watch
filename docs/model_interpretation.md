# What the models rely on

This is my interpretation part. It covers the three original models (LR, DT, RF) and B10, which is our candidate for the final test. Everything here uses 2021-2022 only. The test years were not used.

In short, the three original models mostly learned the season and the temperature. That tells us which days are risky but not which townships. B10 is different. It relies mostly on each township's own fire history. At our cutoff (about 10 alerts per day), history is the only feature group that changes how many reports we catch. The calendar and nearby fires matter a lot only when we send very few alerts.

## Why I looked at groups instead of single features

Most of the 60 original features are close copies of each other. Yug's EDA report found that 147 of the 1,770 feature pairs have a correlation of 0.90 or higher, and 47 of the 60 features are in at least one such pair. If I shuffle only `tmax`, the model can still use `tmax_lag1` or `tmax_roll3`, so `tmax` looks unimportant even if temperature matters.

So I put the features into groups and shuffled a whole group at once. The same row order is used for every column in the group. The columns still agree with each other, but they no longer belong to the right row. If the result gets much worse, the model relied on that group. Each shuffle is repeated 10 times.

## The three original models

I started here before B10 existed, because I wanted the method ready before the team picked a model.

Drop in ROC-AUC when a group is shuffled (bigger means the model relied on it more):

| Group | Decision tree | Logistic regression | Random forest |
| --- | ---: | ---: | ---: |
| Calendar | 0.100 | 0.041 | 0.045 |
| Temperature | 0.089 | 0.010 | 0.049 |
| Solar radiation | 0.066 | 0.063 | 0.032 |
| Precipitation | 0.039 | 0.018 | 0.030 |
| Snow | 0.005 | 0.040 | 0.020 |
| Humidity | -0.012 | 0.067 | 0.016 |

- **The decision tree mostly uses the calendar and temperature.** Its first split is `tmax` at 13.7 degrees. This fits Yug's EDA, where `tmax` had the highest single-feature AUC (0.650).
- **The random forest also leans on temperature and the calendar,** but it spreads more weight over the other groups.
- **I don't trust the temperature number of logistic regression.** Its 24 temperature coefficients add up to 6.8 in size, but only to 0.19 when the signs are kept. The coefficients cancel each other out. That is what correlated features do to a linear model, so single LR coefficients should not be read one by one.
- The negative drop (DT humidity) means the shuffle didn't hurt. I read it as noise.

These groups are mostly about the day, not the place. In the validation review, giving every township the same average score for its date did not lower AP for LR or RF, and none of the three models beat a random choice of 10 townships per day. So they can say "today is risky" but they have little to say about where.

## B10

### What I did

**1. The same shuffle test.** B10 has 22 features in four groups: calendar (4), dryness (8), township history (6) and nearby fires (4). I shuffled each group and looked at AP first.

**2. Then I counted alerts, because AP was not our decision.** Our plan is to alert when the score is 0.00722 or higher. So after each shuffle I also counted how many alerts go out and how many reports they catch. The two views did not agree, and that was the most interesting part.

**3. To understand the disagreement, I repeated the shuffle with fewer and more alerts per day.** I set a cutoff for 1, 2, 5, 10 and 20 alerts per day on 2018-2020, the same way the frozen cutoff was set. The 10-per-day cutoff is the frozen one. The others are only for understanding. I'm not suggesting we change the cutoff.

**4. Then single alerts.** For one township-day, I replace one group's values with the values of a random township-day from 2007-2017 and score it again. I do this 100 times and take the average. That average is the score "if this group looked typical". The difference from the real score shows how much the group pushed the score up or down. I also check if the alert would still be sent. I did this for every alert and every report in 2021-2022.

**5. Four examples, chosen by fixed rules.** I didn't want to pick the cases that look best, so the rules were written first: the hit with the highest score, the hit in the township with the weakest history, the false alarm with the highest score, and the missed report with the lowest score.

### Results

**Shuffling at our cutoff:**

| Shuffled group | AP | Alerts per day | Reports caught (of 155) |
| --- | ---: | ---: | ---: |
| Nothing | 0.162 | 11.6 | 110 |
| Calendar | 0.072 | 12.1 | 113.1 |
| Dryness | 0.124 | 12.1 | 108.8 |
| Township history | 0.016 | 11.7 | 35.6 |
| Nearby fires | 0.046 | 11.9 | 109.1 |

By AP, three groups look important. Without the calendar AP falls by more than half, and without nearby fires it falls to less than a third. However, the number of reports caught only changes when history is shuffled (110 to about 36). The other three stay within about 3 reports of 110, and the 10 repeats themselves differ by about 2. The shuffled rows are averages over the repeats.

**The same test with different numbers of alerts** (reports caught):

| Alerts per day on 2018-2020 | Actual per day in 2021-2022 | Nothing shuffled | Calendar | Dryness | Township history | Nearby fires |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.2 | 58 | 34.1 | 56.6 | 13.9 | 20.9 |
| 2 | 2.6 | 75 | 57.3 | 73.8 | 18.8 | 50.3 |
| 5 | 6.1 | 95 | 88.6 | 92.2 | 26.5 | 88.5 |
| 10 | 11.6 | 110 | 113.1 | 108.8 | 35.6 | 109.1 |
| 20 | 22.9 | 131 | 127.8 | 128.6 | 74.2 | 129.8 |

This explains the disagreement. With about 1 alert per day B10 catches 58 of the 155 reports, and it needs nearby fires and the calendar to do that (58 falls to about 21 and 34). With 10 per day they no longer matter. AP is mostly decided by the very top of the ranking, so it shows the first row of this table, not the row we actually use.

**Single alerts** (one group replaced with typical values):

| | Hits (110) | False alarms (4,841) | Missed reports (45) |
| --- | ---: | ---: | ---: |
| Mean score | 0.097 | 0.026 | 0.003 |
| Decision changes if the calendar is typical | 1% | 6% | 16% |
| Decision changes if dryness is typical | 3% | 9% | 7% |
| Decision changes if township history is typical | 25% | 71% | 29% |
| Decision changes if nearby fires are typical | 1% | 3% | 4% |

For hits and false alarms, "changes" means the alert would not be sent. For missed reports it means an alert would be sent.

- **71% of the false alarms are there because of the township's history.** With a typical history they would be below the cutoff.
- **Hits have high scores for more than one reason.** With a typical history their mean score falls from 0.097 to 0.019. With typical nearby fires it falls to 0.043, and with a typical calendar to 0.048. Most of them stay above the cutoff anyway, so only 25% depend on history alone.
- **Missed reports are held down by history.** With a typical history their mean score would be 0.008, which is above the cutoff, and 29% of them would receive an alert.

**Where the alerts go:**

- Only 27 of the 76 townships ever received an alert in two years.
- The 10 busiest townships received 68% of all alerts, and 13 townships had an alert on more than half of the 428 days.
- 22 of the 45 missed reports were in the 49 townships that never received an alert.

**Four examples:**

| Case | Date | Township | Score | Calendar | Dryness | History | Nearby fires | What the township looked like |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Hit with the highest score | 2021-05-22 | 028085 | 0.405 | +0.25 | +0.16 | +0.35 | +0.23 | 10 report days in the last year, 5 fires within 75 km in the last week |
| Hit in the township with the weakest history | 2021-08-03 | 033075 | 0.0076 | +0.0028 | +0.0035 | -0.0046 | -0.0007 | 2 report days in the last year, 10 fires within 75 km in the last week |
| False alarm with the highest score | 2021-05-23 | 028085 | 0.373 | +0.23 | +0.13 | +0.32 | +0.25 | 11 report days in the last year, 17 fires within 25 km in the last week |
| Missed report with the lowest score | 2021-10-26 | 031115 | 0.0005 | -0.0000 | -0.0002 | -0.0012 | -0.0001 | no report in the last year, no fires within 75 km in the last week |

The four middle columns show how much each group moved the score.

- The first and third cases are the same township on two days in a row, on the Victoria Day long weekend. On May 22 everything pointed the same way and there was a report the next day. On May 23 there had just been many fires nearby (17 within 25 km in the last week, against 1 the day before), so the score stayed high, but no report followed. The model keeps alerting after a burst.
- In the second case history pulled the score down, and the calendar and dryness lifted it just over the cutoff (0.0076 against 0.0072). A list based on history alone would rank this township low.
- In the last case the model had nothing to go on. It was late October, with no recent report in the township and no fires in the region.

The script also saves a figure with the first and third tables (`b10_interpretation.png`). Outputs are ignored by Git, so I'll share the figure separately.

### What this means

1. **At 10 alerts per day, B10 is mostly a "where" model.** It watches the townships with a fire history. This agrees with the dry run of the final test, where B10 was 7.3 reports ahead of the historical list with the same number of alerts, with an interval from -1.7 to +16.6. The lead is small because most of what B10 does at this cutoff is what the list already does.
2. **The "when" information is real, but we mostly don't use it at this cutoff.** Nearby fires and the calendar decide the top of the ranking. If the client could only check one or two townships per day, these groups would matter much more than they do now.
3. **Most false alarms are the price of watching the same places every day.** 13 townships get an alert on most days.
4. **B10 has the same blind spot as the historical list.** It rarely alerts a township without history, and about half of the missed reports were in townships that never got an alert.
5. **The original models and B10 answer different questions.** LR, DT and RF learned which days are risky. B10 learned which townships are risky and uses the day only to sharpen the top.

### Where this is weak

- Shuffling and swapping create rows that don't happen in real life, for example a July date with April dryness. The numbers are rough.
- The four group changes don't add up to the score. In the first example they add up to more than the score itself, because the groups work together.
- "Typical" means a random township-day from 2007-2017. Another reference would give other numbers.
- This shows what the model uses, not what causes fires. I can't tell from this if history means more fires or more people there to report them.
- It uses 2021-2022 only, and we have looked at those years many times.
- I didn't compare B10 with the historical list at 1 to 5 alerts per day. So point 2 is about what B10 uses, not a proof that B10 beats the list there.

## Run it

This needs B10 and the final test settings (`scripts/15_model_experiments.py` and `scripts/16_final_evaluation.py`).

```bash
python scripts/17_interpret_models.py
```

Results go to `outputs/interpretation/`: the shuffle tables for the original models and B10, B10 by number of alerts, the single-alert table, the four examples, the LR coefficients by group, the figure and a summary.

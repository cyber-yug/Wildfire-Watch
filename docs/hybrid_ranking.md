# Historical township risk with weather changing the order

After the validation review, Gautam asked me to try starting from historical township risk and letting weather change the daily order, and to count what each change gains and loses. He also asked me to track how we do on townships with no report history and how long the same township stays selected without a report.

In short, I couldn't find a case where the current models' weather signal made the historical Top-10 better. The best blend tied the historical list. The random forest blend did 7 cases worse, but the interval was −16 to +2, so I'd call that "probably worse", not "proven worse". The only benefit I saw was shorter repeated selections, and that cost hits. One more thing I noticed along the way: the historical list picks the same 10 townships on all 428 validation days.

I used the same dataset, saved models and validation predictions as in the validation review. No models were retrained, and the test years were not used.

## What I did

I didn't get this right on the first try, so here is roughly how it went.

**1. A quick prototype first.** I added the model scores on top of the historical ranking with different weights to see if anything changed at all. Small weights changed almost nothing, and big weights made it clearly worse. That was enough to know it was worth doing properly but probably wouldn't give a big gain.

**2. Choosing the weight without using validation.** I didn't want to pick the weight on 2021–2022 and then score it on 2021–2022, because that's the same problem we had with the max-F1 threshold. I couldn't use the saved models' 2018–2020 scores either, because those models were trained on 2006–2020. Those scores are in-sample, and the random forest's training AP was 0.79 against 0.008 on validation. So I fit temporary models on 2006–2017 with the same settings, picked each weight on 2018–2020, and then applied it once to the saved models' 2021–2022 scores. The temporary models are not saved.

**3. Fixing a tie problem I found while writing tests.** My first version turned scores into 0–1 with a logistic function. When I tested big weights, many scores came out as exactly 0 or 1, which created ties that weren't really there. I changed it to rescale the scores within each date. That keeps the order and doesn't create fake ties. I reran everything, and the results for the weights we actually use didn't change. There's a test for this now.

**4. Going back over the first results.** When I looked at them again, three things bothered me:

- The random forest blend was 7 worse, but with 155 positives I didn't know if that was real. So I added a check that resamples whole dates and compares both lists on the same days.
- My original idea was to change the order only when the weather gives a good reason. But the blend uses one weight every day, so it doesn't show *when*. I split the changes by month, by how strong the weather signal was, and by the historical rank of the township that got pushed out.
- I had only reported the single longest run. When I looked closer, the historical list picks the same 10 townships every day, and one number hides that. So I added how many townships ever get picked and how many sit 30+ days without a report.

**5. Reran everything** after these changes. All 128 tests passed.

## How the blend works

For each township and prediction date:

```text
score = log(historical rate) + weight × weather signal
```

Then I rank the 76 townships each day and take the top 10.

Here's why I set it up this way:

- **Weight 0 gives exactly the historical list.** That way every change can be counted against it. On the log scale, weather raises or lowers a township's base risk instead of replacing it.
- **The weather signal is how far a township's model score is above that day's average.** On a given date, all townships share the same calendar features, so only the differences between townships can change the order. I divided by the overall spread so one weight means about the same for each model. Labels are not used.
- **Each township gets one pseudo-report in its historical rate.** Without it, a township with no reports would have a log rate of minus infinity, and weather could never move it. It doesn't change the historical order.
- **Ties use the expected result of random selection,** the same rule as in the validation review, so the numbers line up.

## Results

### Choosing the weight (2018–2020, 201 positives)

| Weather model | Chosen weight | Hits at that weight | Historical only |
| --- | ---: | ---: | ---: |
| Logistic regression | 0 | 119 | 119 |
| Decision tree | 0.10 | 120 | 119 |
| Random forest | 0.75 | 121 | 119 |

Honestly, these are wins by one or two cases out of 201, which is noise. If I had required the gain to beat noise, all three weights would have been 0, and the result would just be the historical list. I kept the simple rule so the blends could be tested at all, but it's a weak choice.

### Validation (2021–2022, 155 positives, 10 townships per day)

| Ranking | Recall@5 | Recall@10 | Recall@20 | Gained | Lost | Net (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Historical rate | 38.7% | 63.9% | 78.7% | – | – | – |
| History + LR (weight 0) | 38.7% | 63.9% | 78.7% | 0 | 0 | 0 |
| History + DT (weight 0.10) | 40.0% | 63.9% | 79.0% | 1 | 1 | 0 (−3 to +3) |
| History + RF (weight 0.75) | 38.7% | 59.4% | 77.4% | 7 | 14 | −7 (−16 to +2) |
| DT only | 6.0% | 12.9% | 27.8% | 8.7 | 87.7 | −79 (−106 to −54) |
| RF only | 3.9% | 12.3% | 27.1% | 9 | 89 | −80 (−109 to −51) |
| LR only | 1.9% | 5.2% | 19.4% | 5 | 96 | −91 (−122 to −61) |

"Gained" and "lost" are positive township-days compared with the historical Top-10. The intervals come from 5,000 resamples of the 428 dates.

The random forest blend was worse in 93% of the resamples, so it's probably worse, but I can't rule out a small gain. The models on their own are clearly worse. I also saved the full curve over all weights for 2021–2022 (`validation_curve_diagnostic.csv`). I didn't use it to choose anything, and no weight above 0 beat the historical Recall@10 for any model.

### When do the changes help?

- **The random forest blend isn't selective.** It changed the list on 417 of 428 days, 750 swapped-in township-days in total.
- **A strong weather signal didn't help.** Townships brought in with a signal of 2 SD or more covered 60 township-days and caught no fires. Most swaps (490 of 750) came from weak signals below 1 SD, and those caught 5.
- **It swapped better townships for worse ones.** The townships weather brought in had fires on 0.9% of those days (7 of 750). The ones it pushed out would have had 1.9% (14 of 750). All 14 losses were townships ranked 6–10 historically, and 6 of them were in May, which is the peak month.
- **The decision tree blend barely moved.** It changed the list on 131 days, but hits changed on only 2 of those days, one gained and one lost.

So for "when does weather give a good reason to change the order?", I couldn't find a case with these models.

### Townships with no training reports

12 townships had no reports in 2006–2020, and they had 2 positives in 2021–2022.

| Ranking | Caught (of 2) |
| --- | ---: |
| Historical rate and all three blends | 0 |
| DT only | 1.5 (expected, with ties) |
| RF only | 1 |

The blends can't reach these townships. Their historical score is far below the rest, so small weights never lift them into the Top-10. The models on their own caught one, but they lost about 80–90 positives elsewhere. With only two cases, the most I can say is that a fixed historical list will miss them.

### Repeated selections

| Ranking | Townships ever selected | Longest run with no report | Median longest run | Townships with a 30+ day run |
| --- | ---: | ---: | ---: | ---: |
| Historical rate | 10 | 167 | 88.5 | 10 |
| History + LR | 10 | 167 | 88.5 | 10 |
| History + DT | 16 | 167 | 52 | 9 |
| History + RF | 25 | 98 | 12 | 9 |
| LR only | 76 | 54 | 8 | 11 |
| RF only | 76 | 23 | 6 | 0 |
| DT only | 76 | 7 | 2 | 0 |

The historical list picks the same 10 townships every day, and all 10 go 30+ days in a row without a report at some point. The random forest blend spreads it over 25 townships and brings the median run down from 88.5 to 12 days, but 9 townships still have 30+ day runs, and it costs 7 hits. A run here means consecutive selected days with no next-day report. Winter breaks a run.

## Where this is weak

1. **I only tested one kind of weather signal:** the current models' scores. Those models learned which *days* are risky, not how townships compare to each other. So this answers "do these scores help?", not "can weather help?".
2. **The numbers are small:** 201 positives for choosing the weight, 155 for checking it, and 2 for the no-history townships.
3. **The weight was chosen on different models than it was applied to.** It was picked with the temporary 2006–2017 models and applied to the saved 2006–2020 ones. Scaling by the spread makes them comparable, but not the same.
4. **I chose on Recall@10 only.** @5 and @20 are reported but didn't affect the choice.
5. **A long run isn't always bad.** A known hotspot like `028085` (4.4% of training days had a report, against 0.52% overall) may be worth watching every day anyway. The run count doesn't tell us which repeats are acceptable.
6. **Everything here is on 2021–2022.** I didn't look at the test years.

## What I'd suggest

1. Keep the historical list as the benchmark any model has to beat for daily township selection.
2. Stop tuning this blend. I think the problem is the signal, not the weight.
3. If we want weather to matter for townships, we could give a model township history as an input (from earlier years only), so it can learn which townships react to which weather. Another option is to keep one daily slot for the strongest weather signal outside the historical list. I haven't tested either.
4. We should decide as a team how much a repeated alert costs. In these results, shorter repeats only came with fewer hits.

## Run it

From the project folder with the `wildfirewatch` environment active (about one minute):

```bash
python scripts/13_hybrid_ranking.py
```

Results go to `outputs/hybrid_ranking/`. That folder has the chosen weights, both weight curves, the summary, gains and losses, the noise check, the swap breakdowns (by month, signal strength and historical rank), no-history results, run summaries, yearly results, `hybrid_ranking.png`, and a manifest with input hashes. Outputs are ignored by Git, so I'll share the figure and CSVs separately.

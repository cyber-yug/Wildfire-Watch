# Geographic visualization

Township risk maps, a daily slider map and a township ranking for the
76-township study area. The maps use the same scores as the final evaluation
(script 16): B10, the historical list and the original models.

```bash
python scripts/16_final_evaluation.py        # validation dry run: outputs/final_evaluation/validation/
python scripts/18_map_risk.py                # validation maps (2021–2022)
python scripts/18_map_risk.py --split test   # test maps (2023–2025) from the locked run
# add --no-basemap when offline
```

`--split test` reads `reports/final_test/run_1/predictions.parquet`, which is
committed. It only runs when `models/experiments/final_test_lock.json` exists,
and it scores nothing, so it does not touch the test years again.

Notebook: `notebooks/11_geographic_visualization.ipynb`.

## Inputs

| Path | Contents |
| --- | --- |
| `outputs/final_evaluation/validation/predictions.parquet` | Validation dry run of script 16: one row per township and day, one score column per model, `b10_alert` |
| `reports/final_test/run_1/predictions.parquet` | The locked test run, same layout |
| `manifest.json` next to each file | The run's mode and each model's maximum-F1 threshold |
| `data/processed/spatial/final_study_area_townships.csv` | The 76 study townships |
| `data/raw/spatial/alberta_townships.gpkg` | ATS township polygons |

The loader turns the score columns into one row per model, township and day.
These models are mapped:

| Model on the maps | Score column | What "predicted" means for it |
| --- | --- | --- |
| B10 (final model) | `B10` | `b10_alert`: score at or above the frozen cutoff 0.00722, about 10 alerts a day |
| Historical list (2007–2020) | `history 2007-2020` | No rule. It is a ranking only |
| Random forest, logistic regression, decision tree | their own columns | Score at or above the maximum-F1 threshold chosen on 2021–2022 |

The seasonal baseline is scored but not mapped (see Caveats). `A01 original LR`
and `history 2007-2022` are left out: A01 is the experiment copy of the original
logistic regression, and the 2007–2022 list has the same top 20 townships.

## Outputs

`{split}` is `validation` or `test`.

| Path | Contents |
| --- | --- |
| `outputs/maps/{split}_risk_maps.png` | Observed fire days next to each model's risk percentile; the top 10 townships of each model are outlined |
| `outputs/maps/{split}_risk_map.html` | Interactive map: one layer per model plus an observed layer, with tooltips |
| `outputs/maps/{split}_daily_risk_map.html` | Daily slider map: one prediction date at a time, the outcome of the chosen rule, next-day fires outlined |
| `outputs/metrics/daily_prioritization_{split}.csv` | Per model and k: `daily_recall_at_k` (townships ranked within each day), `random_recall_at_k`, `lift_over_random` |
| `outputs/tables/township_risk_ranking_{split}.csv` | Per model and township: `n_days`, `mean_score`, `risk_rank`, `risk_percentile`, `observed_fire_days`, `observed_rate`, `observed_rank`, `predicted_positive_days` |
| `outputs/metrics/township_prioritization_{split}.csv` | Per model and k: `recall_at_k`, `random_recall_at_k`, `lift_over_random`, `spearman_rank_correlation` |

## Results

Test years 2023–2025, 134 fire township-days:

| Model | Daily recall at top 10 | Period recall at top 10 townships | Spearman (mean score vs fire rate) |
| --- | ---: | ---: | ---: |
| B10 (final model) | 54.5% | 55.2% | 0.91 |
| Historical list | 55.2% | 55.2% | 0.80 |
| Random forest | 16.4% | 17.9% | 0.36 |
| Logistic regression | 17.9% | 17.9% | 0.33 |
| Decision tree | 15.1% | 15.7% | 0.32 |
| Random choice | 13.2% | 13.2% | |

With its own rule, B10 caught 79 of 134 fire township-days with 9.6 alerts a
day. These numbers match `reports/final_test/run_1/alerts.csv` and
`daily_topk.csv`.

On the validation years (2021–2022, 155 fire township-days), daily recall at
top 10 is 58.1% for B10, 63.9% for the historical list, 12.9% for the decision
tree, 12.3% for the random forest and 5.2% for logistic regression. B10's alerts
caught 110 of 155 with 11.6 alerts a day.

On the test maps, B10 and the historical list put their top 10 townships in the
southern centre of the study area, where most fires were reported. Logistic
regression and the decision tree put most of their top 10 in the north-east
corner, which had few fires; the random forest put half of its top 10 there.

## How to read the maps

- **Risk percentile, not probability.** The score scale is different for each
  model: B10 and the historical list give probabilities, but the
  `class_weight='balanced'` models give scores that are not calibrated
  probabilities. Each township is coloured by the share of study townships whose
  mean score is at or below its own, so 1.0 is the highest-risk township of that
  model. Raw mean scores appear only in the table and the tooltips.
- **Risk rank** 1 is the township with the highest mean score. Tied scores
  share the lowest rank.
- **Observed fire days** is the number of fire-season days on which at least
  one wildfire was reported in the township the next day (the target
  `reported_next_day`).
- `predicted_positive_days` counts the days the model's own rule predicts a
  fire. It is empty for the historical list.

## Regional prioritization metrics

- **Recall at top k**: the share of fire days that fall in the k highest-ranked
  townships over the whole period (k = 5, 10, 20). Townships tied at the cut-off
  share the remaining places, which is the expected value under random
  tie-breaking.
- **Random recall at top k** = k / 76, the value for a ranking with no skill.
  `lift_over_random` is the ratio of the two.
- **Spearman rank correlation** between each township's mean score and its
  observed fire-day rate.

These metrics rank regions for analysis. They do not allocate resources.

## Daily slider map

`{split}_daily_risk_map.html` steps through the prediction dates (428 for
validation, 642 for test). It opens on B10 with its own rule. For a date `t` and
the model chosen in the panel, the **View** switch picks what the colour shows:

- **Prediction outcome (right or wrong)**, the default, uses the confusion-matrix
  cells for each township on `t+1`:
  - hit, a true positive (blue): fire, predicted;
  - miss, a false negative (orange): fire, not predicted;
  - false alarm, a false positive (aqua): predicted, no fire;
  - correct no-fire, a true negative (gray).
- **Risk percentile** shows each township's rank among the townships on that day.

The **Predicted** switch sets what counts as a positive prediction:

- the model's **top 10 townships that day** (the watch-list use). Equal scores
  are put in a fixed pseudo-random order, so exactly 10 townships are predicted
  each day. Decision trees often give many townships the same score; including
  every tie would predict about 41 a day and inflate recall.
- **the model's own decision rule** from the table above. The historical list has
  no rule, so this option is turned off for it.

On both views, townships with a wildfire reported on `t+1` get a thick black
outline, so colour is never the only cue. The panel names the rule and gives
that day's hits, misses and false alarms, plus period totals (recall,
precision, average number of townships predicted per day). **Next fire day**
jumps to the next date with a fire; the arrow keys and Play step through the
days. The four outcome colours are the first three categorical slots of a
palette checked for colour-vision deficiency across all pairs, plus a neutral
gray.

**Daily recall at top k** (`daily_prioritization_{split}.csv`) is the share of
fire township-days that were in that day's k highest-ranked townships. This
matches how the model would be used: each evening, pick where to watch
tomorrow. The panel's period totals for the top 10 rule use the map's tie
order, so for the decision tree they can differ slightly from this expected
value.

## Caveats

- The seasonal baseline scores by month only, so every township gets the same
  value. It is left off the maps. In the metrics it scores exactly the random
  expectation, and its Spearman correlation is undefined (`NaN`).
- The maximum-F1 thresholds were chosen on 2021–2022. On the validation maps
  they are scored on the same years, so those outcomes are optimistic.
- Few fire days per township (134 in three test years over 76 townships) make
  the ranks of low-activity townships unstable.
- Fires cluster in space. Neighbouring townships are not independent, so
  agreement between the risk map and observed fires can look stronger than it is.
- Weather is the nearest Daymet cell at each township centroid, not a
  township-wide field.
- `scripts/12_review_prioritization.py --map-html` checks the earlier map, which
  was built from script 09's predictions. These maps use script 16's scores, as
  `docs/validation_audit.md` suggests, so that check does not apply to them.

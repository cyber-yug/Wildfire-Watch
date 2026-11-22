# Geographic visualization

Validation-period (2021–2022) risk maps and township ranking for the
76-township study area.

```bash
python scripts/09_evaluate_models.py       # writes outputs/predictions/validation_predictions.csv
python scripts/10_map_validation_risk.py   # add --no-basemap when offline
```

Notebook: `notebooks/11_geographic_visualization.ipynb`.

## Inputs

| Path | Contents |
| --- | --- |
| `outputs/predictions/validation_predictions.csv` | Township-day scores per model from `compare_models` |
| `data/processed/spatial/final_study_area_townships.csv` | The 76 study townships |
| `data/raw/spatial/alberta_townships.gpkg` | ATS township polygons |

`validation_predictions.csv` holds both train and validation rows. Only
`split == "validation"` rows are summarized. Any `test` row raises an error,
because the 2023–2025 test set stays untouched until the final model is chosen.

## Outputs

| Path | Contents |
| --- | --- |
| `outputs/maps/validation_risk_maps.png` | Observed fire days next to each model's risk percentile; the top 10 townships of each model are outlined |
| `outputs/maps/validation_risk_map.html` | Interactive map: one layer per model plus an observed layer, with tooltips |
| `outputs/maps/validation_daily_risk_map.html` | Daily slider map: one prediction date at a time, townships ranked within that day, next-day fires outlined |
| `outputs/metrics/daily_prioritization_validation.csv` | Per model and k: `daily_recall_at_k` (townships ranked within each day), `random_recall_at_k`, `lift_over_random` |
| `outputs/tables/township_risk_ranking_validation.csv` | Per model and township: `n_days`, `mean_score`, `risk_rank`, `risk_percentile`, `observed_fire_days`, `observed_rate`, `observed_rank`, `predicted_positive_days` |
| `outputs/metrics/township_prioritization_validation.csv` | Per model and k: `recall_at_k`, `random_recall_at_k`, `lift_over_random`, `spearman_rank_correlation` |

## How to read the maps

- **Risk percentile, not probability.** Models trained with
  `class_weight='balanced'` give scores that are not calibrated probabilities,
  and the score scale is different for each model. Each township is coloured
  by the share of study townships whose mean validation score is at or below
  its own, so 1.0 is the highest-risk township of that model. Raw mean scores
  appear only in the table and the tooltips.
- **Risk rank** 1 is the township with the highest mean score. Tied scores
  share the lowest rank.
- **Observed fire days** is the number of validation fire-season days on which
  at least one wildfire was reported the next day (the target
  `reported_next_day`).
- `predicted_positive_days` counts days at or above the validation-selected
  maximum-F1 threshold.

## Regional prioritization metrics

- **Recall at top k**: the share of validation fire days that fall in the k
  highest-ranked townships (k = 5, 10, 20). Townships tied at the cut-off share
  the remaining places, which is the expected value under random tie-breaking.
- **Random recall at top k** = k / 76, the value for a ranking with no skill.
  `lift_over_random` is the ratio of the two.
- **Spearman rank correlation** between each township's mean score and its
  observed fire-day rate.

These metrics rank regions for analysis. They do not allocate resources.

## Daily slider map

`validation_daily_risk_map.html` steps through the 428 validation prediction
dates. For a date `t` and the model chosen in the panel, the **View** switch
picks what the colour shows:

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
- every township **at or above the validation-selected maximum-F1 threshold**.
  That threshold was chosen on these same 2021–2022 labels, so it flatters the
  model slightly.

On both views, townships with a wildfire reported on `t+1` get a thick black
outline, so colour is never the only cue. The panel gives that day's hits,
misses and false alarms, plus period totals for the chosen rule (recall,
precision, average number of townships predicted per day). **Next fire day**
jumps to the next date with a fire; the arrow keys and Play step through the
days. The four outcome colours are the first three categorical slots of a
palette checked for colour-vision deficiency across all pairs, plus a neutral
gray.

**Daily recall at top k** (`daily_prioritization_validation.csv`) is the share
of fire township-days that were in that day's k highest-ranked townships. This
matches how the model would be used: each evening, pick where to watch
tomorrow. It can be much lower than the period-average recall above. A model
can rank the long-run hot spots well while its day-to-day ranking adds little,
because the current features carry no township location or fire history.

## Caveats

- The seasonal baseline scores by month only, so every township gets the same
  value. It is left off the maps. In the metrics it scores exactly the random
  expectation, and its Spearman correlation is undefined (`NaN`).
- Two validation fire seasons give few fire days per township, so ranks of
  low-activity townships are unstable.
- Fires cluster in space. Neighbouring townships are not independent, so
  agreement between the risk map and observed fires can look stronger than it is.
- Weather is the nearest Daymet cell at each township centroid, not a
  township-wide field.

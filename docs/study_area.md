# Study area

## Approved region

Our study area is candidate `train_mf10_rank1_expanded`: 76 contiguous Alberta
Township System (ATS) polygons in the southern foothills / east slopes, roughly
50.83–51.97°N and 115.56–114.56°W.

- Config flag: `study_area.finalized: true` in `config/data.yaml`
- Township list: `data/processed/spatial/final_study_area_townships.csv`
- Maps: `outputs/maps/study_area_final.png` and `outputs/maps/study_area_final.html`

The region is a sampling-design choice, not a model feature. We fixed the
township membership using wildfire locations from the training years only.

## How townships were chosen (training years only)

A township is in the region if it belongs to the expanded queen-adjacent
cluster built as follows:

1. Use the training years 2006–2020 (`train_end_year` in `model.yaml`).
2. Take townships with at least 10 training-era wildfire reports and keep the
   largest connected group of them (the activity core).
3. Expand that core to include its queen-adjacent zero-fire and low-activity
   neighbours, and fill any interior holes. Zero-fire townships are kept, not
   dropped.

Validation (2021–2022) and test (2023–2025) years played no part in deciding
which townships are in or out. Fires from those years that fall inside the
fixed polygons are still used as labels later in the pipeline, but they did not
shape the map.

Wildfire records that did not fall inside any polygon (null `TRM` after the
point-in-polygon join) stay unmatched. We don't snap them to the nearest
township.

## Why this candidate

Compared with the other expanded contiguous options, this block is compact (76
townships), keeps local negatives (12 townships with no training-era reports),
and still has enough training positives (1,266 fire-season township-dates;
2,060 training records) for a township-day classifier. It also avoids the
Daymet download cost of the ~600-township northern belts.

It is not the cluster with the most fires in Alberta. The larger
`train_mf5_rank2_expanded` belt is a separate area we kept as a backup, but it
was not approved.

## Limitations

- The region is a foothills sample, not a provincial model. Boreal, parkland
  and grassland fire regimes are outside its scope.
- Twelve townships have only negative township-days in 2006–2020. They may
  have fires in 2021–2025; that is fine because it is a temporal holdout, not
  leakage.
- Three historical wildfires have no polygon match (`2007-CWF172`,
  `2009-LWF134`, `2009-CWF153`). `2009-CWF153` is close to the foothills but
  stays unmatched and is not part of the 76-township labels.
- Daymet weather for all 76 centroids (2006–2025) is in
  `data/processed/weather/study_area_full_township_daily_weather.parquet`, and
  its completeness file reports `"complete": true`. The older 2006 pilot
  extract covers different townships (`068104`, `069104`, `071104`).
- The classes are very imbalanced (about 0.52% positive township-days in the
  training fire season).
- The 1,266 above counts township-dates by report date (April–October). The
  final ML panel labels the day before the report, so it has 1,265 training
  positives: 4 reports on 1 April would label 31 March, which is outside the
  panel, and 3 reports on 1 November label 31 October.

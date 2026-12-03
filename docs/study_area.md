# Study area

## Approved region

The approved WildfireWatch study area is candidate `train_mf10_rank1_expanded`:
76 contiguous Alberta Township System (ATS) polygons in the southern foothills /
east slopes, approximately 50.83–51.97°N and 115.56–114.56°W.

- Config flag: `study_area.finalized: true` in `config/data.yaml`
- Canonical township list: `data/processed/spatial/final_study_area_townships.csv`
- Maps: `outputs/maps/study_area_final.png` and `outputs/maps/study_area_final.html`

This is a **sampling-design** choice, not a model feature. Township membership
was frozen using training-era wildfire geography only.

## Training-period membership rule

A township enters the region if and only if it belongs to the expanded
queen-adjacent cluster built from:

1. Training years **2006–2020** (`model.yaml` `train_end_year`).
2. Townships with at least **10** training-era wildfire reports (the activity
   core of the largest such component).
3. Expansion that **keeps** queen-adjacent zero-fire and low-activity townships
   and fills interior holes. Zero-fire townships are never dropped.

Validation years (2021–2022) and test years (2023–2025) were **not** used to
include or exclude townships. Fires in those years that fall inside the frozen
polygons still label township-days in later pipeline stages; they did not
decide the map.

Unmatched wildfire records (null `TRM` after point-in-polygon join) stay
unmatched. They are not nearest-neighbour snapped into this region.

## Why this candidate

Among expanded contiguous options, this block is compact (76 townships),
keeps local negatives (12 townships with zero training-era reports), and has
enough training positives (1,266 fire-season township-dates; 2,060 training
records) for a township-day classifier without the Daymet cost of the ~600
township northern belts.

It is **not** the highest fire-count cluster in Alberta. The larger
`train_mf5_rank2_expanded` belt remains a geographically distinct backup and
was not approved.

## Limitations

- The region is a foothills sample, not a provincial model. Boreal, parkland,
  and grassland fire regimes are out of scope.
- Twelve townships contribute only negative township-days in 2006–2020; they
  may have fires in 2021–2025, which is allowed and is a temporal holdout, not
  leakage.
- Three historical wildfires have no polygon match (`2007-CWF172`,
  `2009-LWF134`, `2009-CWF153`). `2009-CWF153` is geographically near the
  foothills but remains unmatched and is **not** in the 76-township labels.
- Daymet for these 76 centroids has **not** been downloaded. The existing
  2006 pilot extract covers different townships (`068104`, `069104`, `071104`).
- Class imbalance remains severe (~0.52% positive township-days in the
  training fire season).

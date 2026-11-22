# Architecture

```
config/*.yaml          # years, columns, model hyperparameters
src/wildfirewatch/     # importable library
scripts/               # one-command pipeline stages
notebooks/             # exploratory counterparts of scripts
data/raw → interim → processed
models/trained         # joblib artifacts
outputs/               # maps, figures, metrics, predictions
reports/               # EDA report, figures and tables
```

The scripts add `src/` to `sys.path`, so they run even without installing the
package. Our normal setup is still `pip install -e .`.

Package layout:

- `data`: loading, validating and cleaning the wildfire CSV (`REPORTED_DATE` → `event_date`)
- `spatial`: ATS loading, point-in-polygon join, study-area selection
  (the final region is `train_mf10_rank1_expanded`; its township list is in
  `data/processed/spatial/`)
- `weather`: Daymet client, batch download, concatenation
- `features`: lags, seasonality, and the next-day township-day panel
- `models`: parquet loader, leakage checks, baseline and sklearn estimators, training, tuning grid
- `evaluation`: temporal split, metrics, calibration, validation comparison, `--evaluate-test`
- `visualization`: maps and diagnostic plots
- `utils`: paths, logging, seeds, township ID normalisation

# Architecture

```
config/*.yaml          # years, columns, model hyperparameters
src/wildfirewatch/     # importable library
scripts/               # one-command pipeline stages
notebooks/             # exploratory counterparts of scripts
data/raw → interim → processed
models/trained         # joblib artifacts
outputs/               # maps, figures, metrics, predictions
```

Scripts add `src/` to `sys.path` so the package works without installation, but
`pip install -e .` is the supported workflow.

Package layout:

- `data`: load, validate, clean wildfire CSV (`REPORTED_DATE` → `event_date`)
- `spatial`: ATS load, point-in-polygon join, study-area selection
  (`train_mf10_rank1_expanded` is finalized; township list under
  `data/processed/spatial/`)
- `weather`: Daymet client, batch download, concatenation
- `features`: lags, seasonality, next-day township-day panel
- `models`: parquet loader, leakage checks, baseline + sklearn estimators, training, tuning grid
- `evaluation`: temporal split, metrics, calibration, validation-default comparison, `--evaluate-test`
- `visualization`: maps and diagnostic plots
- `utils`: paths, logging, seeds, township ID normalization

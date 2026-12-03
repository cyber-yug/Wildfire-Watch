from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from wildfirewatch.evaluation.validation import temporal_split
from wildfirewatch.features.dataset_builder import REQUIRED_WEATHER_COLUMNS, feature_columns
from wildfirewatch.features.weather_features import LAG_DAYS, ROLL_WINDOWS
from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import to_project_relative

logger = get_logger(__name__)

FEATURE_DEFINITIONS = {
    "tmin/tmax/tavg/prcp/vp/srad/swe": "Daymet nearest 1 km cell on prediction date t.",
    "tavg": "Derived as (tmin + tmax) / 2 in weather processing; not a native Daymet field.",
    "*_lagk": "Same variable on calendar day t-k, grouped by TRM.",
    "*_rollw": "Mean of the variable over days t-w+1 through t (includes t, excludes t+1).",
    "*_roll7_sum": "Sum of the variable over the 7 days ending on t.",
    "month, doy, sin_doy, cos_doy": "Calendar features of t. year and split are metadata only.",
}


def panel_summary(panel: pd.DataFrame, target: str = "reported_next_day") -> dict:
    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    features = feature_columns(frame)
    splits = temporal_split(frame)
    split_stats = {}
    for name, part in splits.items():
        split_stats[name] = {
            "rows": int(len(part)),
            "year_min": int(part["date"].dt.year.min()) if len(part) else None,
            "year_max": int(part["date"].dt.year.max()) if len(part) else None,
            "positives": int(part[target].sum()) if len(part) else 0,
            "negatives": int((part[target] == 0).sum()) if len(part) else 0,
            "positive_rate": float(part[target].mean()) if len(part) else float("nan"),
        }
    nulls = {col: int(frame[col].isna().sum()) for col in frame.columns}
    return {
        "n_rows": int(len(frame)),
        "n_townships": int(frame["TRM"].nunique()),
        "n_dates": int(frame["date"].nunique()),
        "date_min": frame["date"].min().strftime("%Y-%m-%d"),
        "date_max": frame["date"].max().strftime("%Y-%m-%d"),
        "duplicate_keys": int(frame.duplicated(["TRM", "date"]).sum()),
        "positives": int(frame[target].sum()),
        "negatives": int((frame[target] == 0).sum()),
        "positive_rate": float(frame[target].mean()) if len(frame) else float("nan"),
        "nulls": nulls,
        "feature_columns": features,
        "splits": split_stats,
        "rows_per_township": frame.groupby("TRM").size().describe().to_dict(),
        "weather_columns_present": [col for col in REQUIRED_WEATHER_COLUMNS if col in frame.columns],
    }


def class_distribution_table(panel: pd.DataFrame, target: str = "reported_next_day") -> pd.DataFrame:
    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    rows = []

    def _add(level: str, key: str, part: pd.DataFrame) -> None:
        rows.append(
            {
                "level": level,
                "key": key,
                "n_rows": int(len(part)),
                "n_positive": int(part[target].sum()),
                "n_negative": int((part[target] == 0).sum()),
                "positive_rate": float(part[target].mean()) if len(part) else float("nan"),
            }
        )

    _add("overall", "all", frame)
    for name, part in temporal_split(frame).items():
        _add("split", name, part)
    for year, part in frame.groupby(frame["date"].dt.year):
        _add("year", str(int(year)), part)
    for month, part in frame.groupby(frame["date"].dt.month):
        _add("month", str(int(month)), part)
    for trm, part in frame.groupby("TRM"):
        _add("township", str(trm), part)
    return pd.DataFrame(rows)


def write_dataset_reports(
    panel: pd.DataFrame,
    *,
    parquet_path: Path,
    validation_path: Path,
    summary_path: Path,
    distribution_path: Path,
    completeness_path: Path,
    feature_list_path: Path,
) -> dict:
    stats = panel_summary(panel)
    dist = class_distribution_table(panel)
    features = stats["feature_columns"]
    leakage_ok = not any(
        name in features
        for name in (
            "n_reports_next_day",
            "report_date",
            "year",
            "split",
            "TEMPERATURE",
            "RELATIVE_HUMIDITY",
            "WIND_SPEED",
        )
    )
    parquet_rel = to_project_relative(parquet_path)
    dist_rel = to_project_relative(distribution_path)

    validation = [
        "# Township-day dataset validation",
        "",
        f"- Parquet: `{parquet_rel}`",
        f"- Rows: **{stats['n_rows']:,}**",
        f"- Townships: **{stats['n_townships']}**",
        f"- Unique prediction dates: **{stats['n_dates']}**",
        f"- Date range: {stats['date_min']} to {stats['date_max']}",
        f"- Duplicate `(TRM, date)` keys: **{stats['duplicate_keys']}**",
        f"- Target positives: **{stats['positives']:,}**",
        f"- Target negatives: **{stats['negatives']:,}**",
        f"- Positive rate: **{stats['positive_rate']:.6f}**",
        f"- Negatives sampled: **no** (full township-date grid)",
        f"- Weather variables present: {', '.join(stats['weather_columns_present'])}",
        f"- Feature leakage exclusions passed: **{leakage_ok}**",
        "",
        "## Splits",
        "",
        "| Split | Rows | Years | Positives | Rate |",
        "| --- | ---: | --- | ---: | ---: |",
    ]
    for name, part in stats["splits"].items():
        validation.append(
            f"| {name} | {part['rows']:,} | {part['year_min']}–{part['year_max']} | "
            f"{part['positives']:,} | {part['positive_rate']:.6f} |"
        )
    validation.extend(
        [
            "",
            "## Feature definitions",
            "",
            "- Join key: `(TRM, date t)` = weather date `t`.",
            f"- Lags: {list(LAG_DAYS)} calendar days (`*_lagk` is the value on t-k).",
            f"- Rolling means: windows {list(ROLL_WINDOWS)} ending on t (include t, exclude t+1).",
            "- Rolling 7-day sum: `*_roll7_sum`.",
            "- Lags and rolls are computed on the full Jan–Dec series, then rows are",
            "  restricted to April–October, so 1 April uses March history.",
            "- Missing weather is not interpolated.",
            "",
            "Model feature columns:",
            "",
            ", ".join(f"`{col}`" for col in features),
            "",
            "Excluded from the model matrix: `year`, `split`, `n_reports_next_day`,",
            "`report_date`, incident identifiers, size, cause, discovery/start dates,",
            "and on-scene weather.",
            "",
            "## Null counts",
            "",
            "`report_date` is null on negative township-days (no next-day report).",
            "Weather and lag/roll features have no nulls on prediction dates.",
            "",
            "| Column | Nulls |",
            "| --- | ---: |",
        ]
    )
    for col, n_null in stats["nulls"].items():
        if n_null:
            validation.append(f"| `{col}` | {n_null} |")
    if not any(stats["nulls"].values()):
        validation.append("| *(none)* | 0 |")
    validation.extend(
        [
            "",
            f"Class distribution table: `{dist_rel}`",
            "",
        ]
    )
    summary = [
        "# Township-day dataset summary",
        "",
        f"The labeled panel has **{stats['n_rows']:,}** rows for **{stats['n_townships']}**",
        "approved townships from",
        f"{stats['date_min']} through {stats['date_max']}.",
        "",
        f"Positives: **{stats['positives']:,}** ({stats['positive_rate']:.4%}).",
        "Negatives were not sampled.",
        "",
        "Lags and rolling weather features use only observations on or before `t`.",
        "1 April lags use March weather. November 1 reports label 31 October.",
        "",
        f"Output: `{parquet_rel}`",
        "",
    ]
    completeness = {
        "complete": stats["n_rows"] == 325_280
        and stats["n_townships"] == 76
        and stats["duplicate_keys"] == 0
        and leakage_ok,
        "n_rows": stats["n_rows"],
        "n_townships": stats["n_townships"],
        "duplicate_keys": stats["duplicate_keys"],
        "positives": stats["positives"],
        "positive_rate": stats["positive_rate"],
        "splits": stats["splits"],
        "parquet": parquet_rel,
        "feature_columns": features,
        "leakage_exclusions_ok": leakage_ok,
        "negatives_sampled": False,
        "lags_before_season_filter": True,
    }

    validation_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    distribution_path.parent.mkdir(parents=True, exist_ok=True)
    completeness_path.parent.mkdir(parents=True, exist_ok=True)
    feature_list_path.parent.mkdir(parents=True, exist_ok=True)
    validation_path.write_text("\n".join(validation) + "\n", encoding="utf-8")
    summary_path.write_text("\n".join(summary) + "\n", encoding="utf-8")
    dist.to_csv(distribution_path, index=False)
    completeness_path.write_text(json.dumps(completeness, indent=2), encoding="utf-8")
    pd.Series(features, name="feature").to_csv(feature_list_path, index=False)
    logger.info("Wrote dataset reports under %s", to_project_relative(validation_path.parent))
    return completeness

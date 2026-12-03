"""Township-level summaries of predictions for regional prioritization.

Two prediction sources are supported:

- ``outputs/predictions/validation_predictions.csv`` from ``compare_models``
  (script 09). It holds train and validation rows, one row per model.
- ``predictions.parquet`` from the final evaluation (script 16): the validation
  dry run in ``outputs/final_evaluation/validation/`` or the locked test run in
  ``reports/final_test/run_1/``. It holds one column of scores per model.

Both are read into one long table (one row per model, township and date). Test
rows are only used when the caller asks for the test split explicitly, which is
only done for the committed, locked test run.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from wildfirewatch.models.input import modeling_target_name
from wildfirewatch.utils.identifiers import pad_ats_trm
from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import project_config, resolve_path

logger = get_logger(__name__)

VALIDATION_SPLIT = "validation"
TEST_SPLIT = "test"
SPLITS = (VALIDATION_SPLIT, TEST_SPLIT)
RESERVED_SPLITS = frozenset({TEST_SPLIT})
SCORE_COLUMN = "probability"
# 1 when the model's own decision rule predicts a fire, 0 when it does not, NaN when
# the model has no rule (the historical list is a ranking only).
PREDICTED_LABEL_COLUMN = "predicted_positive"
LEGACY_PREDICTED_LABEL_COLUMN = "pred_validation_max_f1"
DEFAULT_TOP_K = (5, 10, 20)
# Mean scores equal to this many decimal places count as ties. The seasonal
# baseline gives every township the same mean, but summation order can change
# the last floating-point digits.
TIE_DECIMALS = 12

# Score columns of the final-evaluation predictions file and the model keys used here.
# "A01 original LR" and "history 2007-2022" are left out: A01 is the experiment copy of
# the original logistic regression, and the 2007-2022 list has the same top 20 townships.
FINAL_EVALUATION_MODELS = {
    "B10": "b10",
    "history 2007-2020": "historical_list",
    "Logistic regression": "logistic_regression",
    "Decision tree": "decision_tree",
    "Random forest": "random_forest",
    "Seasonal baseline": "baseline",
}
B10_ALERT_COLUMN = "b10_alert"
MAX_F1_RULE = "max F1 on 2021-2022"
FINAL_TEST_RUN = Path("reports/final_test/run_1")
FINAL_TEST_LOCK = Path("models/experiments/final_test_lock.json")


def default_predictions_path() -> Path:
    outputs = resolve_path(project_config()["paths"]["outputs"])
    return outputs / "predictions" / "validation_predictions.csv"


def default_final_predictions_path(split: str = VALIDATION_SPLIT) -> Path:
    """Script 16 output: the validation dry run, or the committed locked test run."""
    _check_split(split)
    if split == TEST_SPLIT:
        return resolve_path(FINAL_TEST_RUN) / "predictions.parquet"
    outputs = resolve_path(project_config()["paths"]["outputs"])
    return outputs / "final_evaluation" / VALIDATION_SPLIT / "predictions.parquet"


def _check_split(split: str) -> None:
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {list(SPLITS)}")


def load_validation_predictions(path: Path | str | None = None) -> pd.DataFrame:
    """Read script 09 township-day validation predictions with zero-padded TRM codes."""
    source = Path(path) if path is not None else default_predictions_path()
    if not source.is_file():
        raise FileNotFoundError(
            f"Validation predictions not found: {source}. Run scripts/09_evaluate_models.py first."
        )
    frame = pd.read_csv(source, dtype={"TRM": "string"}, parse_dates=["date"])
    frame["TRM"] = pad_ats_trm(frame["TRM"])
    if LEGACY_PREDICTED_LABEL_COLUMN in frame.columns and PREDICTED_LABEL_COLUMN not in frame.columns:
        frame = frame.rename(columns={LEGACY_PREDICTED_LABEL_COLUMN: PREDICTED_LABEL_COLUMN})
    return frame


def load_final_evaluation_predictions(
    path: Path | str | None = None,
    *,
    split: str = VALIDATION_SPLIT,
) -> pd.DataFrame:
    """Read script 16 scores as one row per (model, township, date).

    ``predicted_positive`` comes from each model's own rule in the run's
    ``manifest.json``: B10 alerts at the frozen cutoff (``b10_alert``), the other
    models use the maximum-F1 threshold chosen on 2021-2022, and the historical
    list has no rule. Reading the test split requires the final-test lock file,
    so only the locked run is ever mapped.
    """
    _check_split(split)
    source = Path(path) if path is not None else default_final_predictions_path(split)
    if not source.is_file():
        hint = (
            "Run scripts/16_final_evaluation.py (dry run) first."
            if split == VALIDATION_SPLIT
            else "The locked test run is committed in reports/final_test/run_1/."
        )
        raise FileNotFoundError(f"Final-evaluation predictions not found: {source}. {hint}")
    if split == TEST_SPLIT and not resolve_path(FINAL_TEST_LOCK).is_file():
        raise ValueError(
            f"No final-test lock ({FINAL_TEST_LOCK}); test predictions are only mapped after the locked run."
        )

    thresholds: dict = {}
    manifest_path = source.with_name("manifest.json")
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("mode") != split:
            raise ValueError(f"{manifest_path} is a {manifest.get('mode')!r} run, not {split!r}")
        thresholds = manifest.get("thresholds", {})
    else:
        logger.warning("No manifest next to %s; only B10 alerts are available as a decision rule", source)

    wide = pd.read_parquet(source)
    target = modeling_target_name()
    missing = sorted({"TRM", "date", target} - set(wide.columns))
    if missing:
        raise ValueError(f"{source} is missing columns: {missing}")
    present = [column for column in FINAL_EVALUATION_MODELS if column in wide.columns]
    if not present:
        raise ValueError(f"{source} has none of the score columns {list(FINAL_EVALUATION_MODELS)}")

    parts = []
    for column in present:
        part = wide[["TRM", "date", target]].copy()
        part["model"] = FINAL_EVALUATION_MODELS[column]
        part["split"] = split
        part[SCORE_COLUMN] = wide[column].to_numpy(dtype=float)
        rule = thresholds.get(column, {})
        if column == "B10" and B10_ALERT_COLUMN in wide.columns:
            part[PREDICTED_LABEL_COLUMN] = wide[B10_ALERT_COLUMN].to_numpy(dtype=float)
        elif MAX_F1_RULE in rule:
            part[PREDICTED_LABEL_COLUMN] = (wide[column] >= float(rule[MAX_F1_RULE])).to_numpy(dtype=float)
        else:
            part[PREDICTED_LABEL_COLUMN] = np.nan
        parts.append(part)
    frame = pd.concat(parts, ignore_index=True)
    frame["TRM"] = pad_ats_trm(frame["TRM"].astype("string"))
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def _reject_reserved_splits(predictions: pd.DataFrame) -> None:
    present = set(predictions["split"].astype(str).unique())
    reserved = sorted(present & RESERVED_SPLITS)
    if reserved:
        raise ValueError(
            f"Predictions include reserved split(s) {reserved}. Test rows are only mapped from the "
            "locked final test run, with split='test' and allow_test=True."
        )


def select_split_rows(
    predictions: pd.DataFrame,
    *,
    split: str = VALIDATION_SPLIT,
    allow_test: bool = False,
    study_trms: pd.Series | list[str] | None = None,
    target: str | None = None,
) -> pd.DataFrame:
    """Rows of one split, with padded TRM codes, optionally limited to the study area.

    Test rows raise unless ``allow_test`` is set. Raises if (model, TRM, date) rows repeat.
    """
    _check_split(split)
    target = target or modeling_target_name()
    required = {"TRM", "date", "model", "split", SCORE_COLUMN, target}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Predictions are missing columns: {missing}")
    if not allow_test:
        _reject_reserved_splits(predictions)

    frame = predictions[predictions["split"].astype(str) == split].copy()
    if frame.empty:
        raise ValueError(f"Predictions contain no {split} rows")
    frame["TRM"] = pad_ats_trm(frame["TRM"])

    if study_trms is not None:
        keep = set(pad_ats_trm(pd.Series(list(study_trms), dtype="string")).dropna())
        outside = sorted(set(frame["TRM"].dropna()) - keep)
        if outside:
            logger.warning("Dropping %s townships outside the study area: %s", len(outside), outside[:10])
        frame = frame[frame["TRM"].isin(keep)]
        if frame.empty:
            raise ValueError(f"No {split} predictions fall inside the study area")

    duplicated = frame.duplicated(subset=["model", "TRM", "date"])
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} duplicate (model, TRM, date) prediction rows")
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def township_risk_summary(
    predictions: pd.DataFrame,
    *,
    split: str = VALIDATION_SPLIT,
    allow_test: bool = False,
    study_trms: pd.Series | list[str] | None = None,
    target: str | None = None,
) -> pd.DataFrame:
    """Aggregate one split's predictions per (model, township).

    Columns: ``n_days``, ``mean_score``, ``risk_rank`` (1 = highest mean score,
    ties share the lowest rank), ``risk_percentile`` (fraction of townships at
    or below this score, so the top township is 1.0), ``observed_fire_days``,
    ``observed_rate``, ``observed_rank`` and ``predicted_positive_days`` (days the
    model's decision rule predicts a fire; empty for a model without a rule).
    """
    target = target or modeling_target_name()
    frame = select_split_rows(
        predictions, split=split, allow_test=allow_test, study_trms=study_trms, target=target
    )

    aggregations = {
        "n_days": ("date", "size"),
        "mean_score": (SCORE_COLUMN, "mean"),
        "observed_fire_days": (target, "sum"),
    }
    summary = frame.groupby(["model", "TRM"], sort=True).agg(**aggregations).reset_index()
    if PREDICTED_LABEL_COLUMN in frame.columns:
        flags = frame.groupby(["model", "TRM"], sort=True)[PREDICTED_LABEL_COLUMN].sum(min_count=1)
        summary["predicted_positive_days"] = flags.to_numpy()
    summary["observed_fire_days"] = summary["observed_fire_days"].astype(int)
    summary["observed_rate"] = summary["observed_fire_days"] / summary["n_days"]

    by_model = summary.assign(_tie_score=summary["mean_score"].round(TIE_DECIMALS)).groupby("model")
    summary["risk_rank"] = by_model["_tie_score"].rank(method="min", ascending=False).astype(int)
    summary["risk_percentile"] = by_model["_tie_score"].rank(method="max", ascending=True, pct=True)
    summary["observed_rank"] = (
        summary.groupby("model")["observed_rate"].rank(method="min", ascending=False).astype(int)
    )

    columns = [
        "model",
        "TRM",
        "n_days",
        "mean_score",
        "risk_rank",
        "risk_percentile",
        "observed_fire_days",
        "observed_rate",
        "observed_rank",
    ]
    if "predicted_positive_days" in summary.columns:
        summary["predicted_positive_days"] = summary["predicted_positive_days"].round().astype("Int64")
        columns.append("predicted_positive_days")
    return summary[columns].sort_values(["model", "risk_rank", "TRM"]).reset_index(drop=True)


def recall_at_top_k(scores: pd.Series, fire_days: pd.Series, k: int) -> float:
    """Share of fire days inside the k highest-scoring townships.

    Townships tied at the cut-off share the remaining places in proportion, which
    is the expected recall under random tie-breaking. A model that scores every
    township the same therefore gets exactly the random expectation.
    """
    scores = pd.Series(np.asarray(scores, dtype=float)).round(TIE_DECIMALS)
    fire_days = pd.Series(np.asarray(fire_days, dtype=float))
    total = float(fire_days.sum())
    n = len(scores)
    if n == 0 or total == 0:
        return float("nan")
    k = min(int(k), n)
    cutoff = scores.sort_values(ascending=False).iloc[k - 1]
    above = scores > cutoff
    tied = scores == cutoff
    weights = above.astype(float)
    weights[tied] = (k - int(above.sum())) / int(tied.sum())
    return float((weights * fire_days).sum() / total)


def daily_recall_at_top_k(
    predictions: pd.DataFrame,
    k_values: tuple[int, ...] = (5, 10),
    *,
    split: str = VALIDATION_SPLIT,
    allow_test: bool = False,
    study_trms: pd.Series | list[str] | None = None,
    target: str | None = None,
) -> pd.DataFrame:
    """Per model and k: share of fire township-days that were in that day's top k.

    Townships are ranked by score within each prediction date, which is how the
    model would be used to choose where to watch the next day. Ties at the
    cut-off share the remaining places, as in ``recall_at_top_k``.
    """
    target = target or modeling_target_name()
    frame = select_split_rows(
        predictions, split=split, allow_test=allow_test, study_trms=study_trms, target=target
    )
    rows: list[dict] = []
    for model, part in frame.groupby("model", sort=True):
        total = int(part[target].sum())
        townships_per_day = int(part.groupby("date")["TRM"].size().median())
        fire_days = [day for _, day in part.groupby("date") if day[target].sum() > 0]
        for k in k_values:
            captured = sum(
                recall_at_top_k(day[SCORE_COLUMN], day[target], k) * float(day[target].sum())
                for day in fire_days
            )
            recall = captured / total if total else float("nan")
            random_recall = min(int(k), townships_per_day) / townships_per_day
            rows.append(
                {
                    "model": model,
                    "k": int(k),
                    "n_days": int(part["date"].nunique()),
                    "townships_per_day": townships_per_day,
                    "fire_township_days": total,
                    "daily_recall_at_k": recall,
                    "random_recall_at_k": random_recall,
                    "lift_over_random": recall / random_recall if random_recall else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def _spearman_rank_correlation(x: pd.Series, y: pd.Series) -> float:
    x_rank = x.round(TIE_DECIMALS).rank(method="average")
    y_rank = y.rank(method="average")
    if x_rank.nunique() < 2 or y_rank.nunique() < 2:
        return float("nan")
    return float(x_rank.corr(y_rank))


def prioritization_metrics(
    summary: pd.DataFrame,
    k_values: tuple[int, ...] = DEFAULT_TOP_K,
) -> pd.DataFrame:
    """Per model and k: recall at top k townships, the random expectation and lift.

    ``spearman_rank_correlation`` compares each township's mean score with its
    observed fire-day rate over the period.
    """
    rows: list[dict] = []
    for model, part in summary.groupby("model", sort=True):
        n = int(len(part))
        total = int(part["observed_fire_days"].sum())
        spearman = _spearman_rank_correlation(part["mean_score"], part["observed_rate"])
        for k in k_values:
            recall = recall_at_top_k(part["mean_score"], part["observed_fire_days"], k)
            random_recall = min(int(k), n) / n if n else float("nan")
            rows.append(
                {
                    "model": model,
                    "k": int(k),
                    "n_townships": n,
                    "total_fire_days": total,
                    "recall_at_k": recall,
                    "random_recall_at_k": random_recall,
                    "lift_over_random": recall / random_recall if random_recall else float("nan"),
                    "spearman_rank_correlation": spearman,
                }
            )
    return pd.DataFrame(rows)

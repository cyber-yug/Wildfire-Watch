"""Township-level summaries of validation predictions for regional prioritization.

Scores come from ``outputs/predictions/validation_predictions.csv`` written by
``compare_models``. That file holds train and validation rows; only validation
rows are summarized here, and any test row is rejected.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from wildfirewatch.models.input import modeling_target_name
from wildfirewatch.utils.identifiers import pad_ats_trm
from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import project_config, resolve_path

logger = get_logger(__name__)

VALIDATION_SPLIT = "validation"
RESERVED_SPLITS = frozenset({"test"})
SCORE_COLUMN = "probability"
PREDICTED_LABEL_COLUMN = "pred_validation_max_f1"
DEFAULT_TOP_K = (5, 10, 20)
# Mean scores equal to this many decimal places count as ties. The seasonal
# baseline gives every township the same mean, but summation order can change
# the last floating-point digits.
TIE_DECIMALS = 12


def default_predictions_path() -> Path:
    outputs = resolve_path(project_config()["paths"]["outputs"])
    return outputs / "predictions" / "validation_predictions.csv"


def load_validation_predictions(path: Path | str | None = None) -> pd.DataFrame:
    """Read township-day validation predictions with zero-padded TRM codes."""
    source = Path(path) if path is not None else default_predictions_path()
    if not source.is_file():
        raise FileNotFoundError(
            f"Validation predictions not found: {source}. Run scripts/09_evaluate_models.py first."
        )
    frame = pd.read_csv(source, dtype={"TRM": "string"}, parse_dates=["date"])
    frame["TRM"] = pad_ats_trm(frame["TRM"])
    return frame


def _reject_reserved_splits(predictions: pd.DataFrame) -> None:
    present = set(predictions["split"].astype(str).unique())
    reserved = sorted(present & RESERVED_SPLITS)
    if reserved:
        raise ValueError(
            f"Predictions include reserved split(s) {reserved}. Township risk maps use "
            "validation rows only; the 2023-2025 test set stays untouched until the final model is chosen."
        )


def select_validation_rows(
    predictions: pd.DataFrame,
    *,
    study_trms: pd.Series | list[str] | None = None,
    target: str | None = None,
) -> pd.DataFrame:
    """Validation rows only, with padded TRM codes, optionally limited to the study area.

    Raises if any test row is present or if (model, TRM, date) rows repeat.
    """
    target = target or modeling_target_name()
    required = {"TRM", "date", "model", "split", SCORE_COLUMN, target}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Predictions are missing columns: {missing}")
    _reject_reserved_splits(predictions)

    frame = predictions[predictions["split"].astype(str) == VALIDATION_SPLIT].copy()
    if frame.empty:
        raise ValueError("Predictions contain no validation rows")
    frame["TRM"] = pad_ats_trm(frame["TRM"])

    if study_trms is not None:
        keep = set(pad_ats_trm(pd.Series(list(study_trms), dtype="string")).dropna())
        outside = sorted(set(frame["TRM"].dropna()) - keep)
        if outside:
            logger.warning("Dropping %s townships outside the study area: %s", len(outside), outside[:10])
        frame = frame[frame["TRM"].isin(keep)]
        if frame.empty:
            raise ValueError("No validation predictions fall inside the study area")

    duplicated = frame.duplicated(subset=["model", "TRM", "date"])
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} duplicate (model, TRM, date) prediction rows")
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def township_risk_summary(
    predictions: pd.DataFrame,
    *,
    study_trms: pd.Series | list[str] | None = None,
    target: str | None = None,
) -> pd.DataFrame:
    """Aggregate validation predictions per (model, township).

    Columns: ``n_days``, ``mean_score``, ``risk_rank`` (1 = highest mean score,
    ties share the lowest rank), ``risk_percentile`` (fraction of townships at
    or below this score, so the top township is 1.0), ``observed_fire_days``,
    ``observed_rate``, ``observed_rank`` and ``predicted_positive_days`` (days at
    or above the validation-selected maximum-F1 threshold).
    """
    target = target or modeling_target_name()
    frame = select_validation_rows(predictions, study_trms=study_trms, target=target)

    aggregations = {
        "n_days": ("date", "size"),
        "mean_score": (SCORE_COLUMN, "mean"),
        "observed_fire_days": (target, "sum"),
    }
    if PREDICTED_LABEL_COLUMN in frame.columns:
        aggregations["predicted_positive_days"] = (PREDICTED_LABEL_COLUMN, "sum")
    summary = frame.groupby(["model", "TRM"], sort=True).agg(**aggregations).reset_index()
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
        summary["predicted_positive_days"] = summary["predicted_positive_days"].astype(int)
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
    study_trms: pd.Series | list[str] | None = None,
    target: str | None = None,
) -> pd.DataFrame:
    """Per model and k: share of validation fire township-days that were in that day's top k.

    Townships are ranked by score within each prediction date, which is how the
    model would be used to choose where to watch the next day. Ties at the
    cut-off share the remaining places, as in ``recall_at_top_k``.
    """
    target = target or modeling_target_name()
    frame = select_validation_rows(predictions, study_trms=study_trms, target=target)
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
    observed fire-day rate over the validation period.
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

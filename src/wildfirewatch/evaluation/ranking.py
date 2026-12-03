"""Vectorised daily Top-K ranking metrics for experiments.

Same definitions as ``evaluation.audit.daily_prioritization``:

* Each prediction date, the K highest-scoring townships are selected.
* Ties at the cutoff are resolved by the *expected* result of a random choice
  among the tied townships (scores rounded to ``TIE_DECIMALS``).
* Recall@K is **pooled** over days: expected hits / all positives.
  Precision@K is pooled: expected hits / (K x number of days).
* The random reference selects K of the day's townships uniformly at random,
  so its expected hits on a day are ``positives_that_day * K / n_townships``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from wildfirewatch.evaluation.audit import TIE_DECIMALS

TARGET = "reported_next_day"


def selection_probability(frame: pd.DataFrame, score: str, k: int, date_col: str = "date") -> pd.Series:
    """Probability that each row is in its date's Top-K, averaging over ties."""
    if k < 1:
        raise ValueError("k must be a positive integer")
    rounded = frame[score].round(TIE_DECIMALS)
    by_date = rounded.groupby(frame[date_col])
    best = by_date.rank(method="min", ascending=False)
    worst = by_date.rank(method="max", ascending=False)
    size = frame.groupby(date_col)[score].transform("size")
    count = np.minimum(k, size)
    prob = ((count - best + 1) / (worst - best + 1)).clip(0, 1)
    return prob.where(best <= count, 0.0)


def daily_topk(
    frame: pd.DataFrame,
    score: str,
    k_values=(5, 10, 20),
    *,
    target: str = TARGET,
    date_col: str = "date",
) -> dict[str, float]:
    if frame.duplicated(["TRM", date_col]).any():
        raise ValueError("Duplicate township/date rows")
    y = frame[target].astype(float)
    total = float(y.sum())
    n_days = frame[date_col].nunique()
    size = frame.groupby(date_col)[target].transform("size")
    out: dict[str, float] = {}
    for k in k_values:
        hits = float((selection_probability(frame, score, k, date_col) * y).sum())
        random_hits = float((y * np.minimum(k, size) / size).sum())
        selections = float(frame.groupby(date_col).size().clip(upper=k).sum())
        out[f"recall_at_{k}"] = hits / total if total else np.nan
        out[f"precision_at_{k}"] = hits / selections
        out[f"random_recall_at_{k}"] = random_hits / total if total else np.nan
        out[f"hits_at_{k}"] = hits
    out["positives"] = total
    out["n_days"] = float(n_days)
    return out


def budget_cutoff(scores, total: int) -> float:
    """Score of the ``total``-th highest row: alert on ``score >= cutoff``.

    Chosen on one period and then kept fixed, so later periods can send more
    or fewer alerts than ``total``. Scores are rounded to ``TIE_DECIMALS``
    like every other ranking here.
    """
    rounded = pd.Series(np.asarray(scores, dtype=float)).round(TIE_DECIMALS)
    if not np.isfinite(rounded).all():
        raise ValueError("Scores must be finite")
    if not isinstance(total, (int, np.integer)) or not 0 < total <= len(rounded):
        raise ValueError("total must be a positive integer no larger than the number of rows")
    return float(rounded.nlargest(int(total)).iloc[-1])


def cutoff_selection(frame: pd.DataFrame, scores, cutoff: float, *, model: str) -> pd.DataFrame:
    """Alert on every row with ``score >= cutoff``.

    The output has the same columns as ``alert_budget.budget_selection``, so
    ``alerts_per_day``, ``swap_comparison`` and ``paired_day_bootstrap`` work on it.
    """
    out = frame[["TRM", "date", TARGET]].copy().reset_index(drop=True)
    out["model"] = model
    out["probability"] = np.asarray(scores, dtype=float)
    if len(out) != len(frame) or not np.isfinite(out["probability"]).all():
        raise ValueError("One finite score is needed per row")
    out["weight"] = (out["probability"].round(TIE_DECIMALS) >= cutoff).astype(float)
    out["expected_hits"] = out["weight"] * out[TARGET]
    out["expected_false_alarms"] = out["weight"] * (1 - out[TARGET])
    return out[["model", "TRM", "date", TARGET, "probability", "weight", "expected_hits", "expected_false_alarms"]]

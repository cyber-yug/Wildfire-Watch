"""Let historical risk decide where to alert and weather decide how many alerts each day gets.

For township ``i`` on prediction date ``t``:

    score = log(historical rate_i) + beta * log(day risk_t)

``day risk_t`` is the study-area mean model score on that date. The highest
scores across the whole period are selected until a fixed total is used up,
so busy-looking days get more alerts and quiet days get fewer. With
``beta = 0`` every day looks the same and the result is exactly the fixed
historical Top-K list.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from wildfirewatch.evaluation.audit import KEYS, TARGET, TIE_DECIMALS

DEFAULT_BETAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)
RISK_FLOOR = 1e-12


def day_risk(frame: pd.DataFrame, probability) -> pd.Series:
    """Mean model score across townships for each date. Labels are not used."""
    p = pd.Series(np.asarray(probability, dtype=float), index=frame.index)
    if len(p) != len(frame) or not np.isfinite(p).all():
        raise ValueError("One finite model score is needed per row")
    return p.groupby(frame["date"]).mean().clip(lower=RISK_FLOOR)


def budget_scores(frame: pd.DataFrame, rates: pd.Series, risk: pd.Series, beta: float) -> np.ndarray:
    if beta < 0:
        raise ValueError("beta must be zero or positive")
    base = frame["TRM"].map(rates)
    days = frame["date"].map(risk)
    if base.isna().any():
        raise ValueError("Township has no training rate")
    if days.isna().any():
        raise ValueError("Date has no day risk")
    return np.log(base.to_numpy(dtype=float)) + beta * np.log(days.to_numpy(dtype=float))


def budget_selection(frame: pd.DataFrame, scores, total: int, *, model: str) -> pd.DataFrame:
    """Select the ``total`` highest township-days over the period.

    Rows tied at the cutoff share the remaining places, which is the expected
    result of a random choice among them. The output has the same columns as
    ``priority_diagnostics.selection_weights``.
    """
    if not isinstance(total, (int, np.integer)) or not 0 < total <= len(frame):
        raise ValueError("total must be a positive integer no larger than the number of rows")
    out = frame[[*KEYS, TARGET]].copy().reset_index(drop=True)
    out["model"] = model
    out["probability"] = np.asarray(scores, dtype=float)
    rounded = out["probability"].round(TIE_DECIMALS)
    cutoff = rounded.nlargest(int(total)).iloc[-1]
    above, tied = rounded > cutoff, rounded == cutoff
    out["weight"] = 0.0
    out.loc[above, "weight"] = 1.0
    out.loc[tied, "weight"] = (total - above.sum()) / tied.sum()
    out["expected_hits"] = out["weight"] * out[TARGET]
    out["expected_false_alarms"] = out["weight"] * (1 - out[TARGET])
    return out[["model", *KEYS, TARGET, "probability", "weight", "expected_hits", "expected_false_alarms"]]


def alerts_per_day(selected: pd.DataFrame) -> pd.DataFrame:
    """How uneven the daily alert counts become."""
    daily = selected.groupby(["model", "date"])["weight"].sum()
    grouped = daily.groupby("model")
    return pd.DataFrame({
        "min_alerts_per_day": grouped.min(), "median_alerts_per_day": grouped.median(),
        "max_alerts_per_day": grouped.max(),
        "days_with_no_alerts": grouped.apply(lambda d: int((d < 1e-9).sum())),
    }).rename_axis("model").reset_index()


def budget_curve(
    frame: pd.DataFrame,
    rates: pd.Series,
    risk: pd.Series,
    *,
    risk_source: str,
    betas: Iterable[float] = DEFAULT_BETAS,
    per_day: Iterable[int] = (5, 10, 20),
) -> pd.DataFrame:
    n_days = frame["date"].nunique()
    positives = int(frame[TARGET].sum())
    rows = []
    for beta in betas:
        scores = budget_scores(frame, rates, risk, beta)
        for k in per_day:
            selected = budget_selection(frame, scores, k * n_days, model=risk_source)
            hits = selected["expected_hits"].sum()
            rows.append({
                "risk_source": risk_source, "beta": float(beta), "alerts_per_day": k,
                "total_alerts": k * n_days, "expected_hits": hits, "positives": positives,
                "recall": hits / positives if positives else np.nan, "precision": hits / (k * n_days),
            })
    return pd.DataFrame(rows)


def choose_beta(curve: pd.DataFrame, *, alerts_per_day: int = 10) -> pd.DataFrame:
    """Most hits at the given budget for each risk source; ties keep the smaller beta."""
    part = curve.loc[curve["alerts_per_day"].eq(alerts_per_day)]
    if part.empty:
        raise ValueError(f"No results for {alerts_per_day} alerts per day")
    rows = []
    for source, group in part.groupby("risk_source"):
        flat = group.loc[group["beta"].eq(0)]
        if len(flat) != 1:
            raise ValueError("The curve must include beta 0 (fixed historical list)")
        best = group["expected_hits"].max()
        chosen = group.loc[np.isclose(group["expected_hits"], best)].sort_values("beta").iloc[0]
        rows.append({
            "risk_source": source, "alerts_per_day": alerts_per_day, "beta": chosen["beta"],
            "selection_recall": chosen["recall"], "fixed_list_recall": flat.iloc[0]["recall"],
            "selection_gain_hits": chosen["expected_hits"] - flat.iloc[0]["expected_hits"],
            "selection_positives": int(chosen["positives"]),
        })
    return pd.DataFrame(rows)

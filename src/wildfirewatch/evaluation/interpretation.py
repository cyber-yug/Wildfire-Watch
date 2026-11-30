"""Explain fitted models by feature group.

Many features are near copies of each other (lags and rolling means of the
same weather variable, ``month`` and ``doy``). Shuffling one feature at a time
understates importance because a similar feature fills in. So everything here
works on a whole group at once.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from wildfirewatch.evaluation.audit import TIE_DECIMALS
from wildfirewatch.features.engineered_features import DRYNESS_FEATURES, HISTORY_FEATURES, NEIGHBOUR_FEATURES

CALENDAR = ["month", "doy", "sin_doy", "cos_doy"]
ENGINEERED_GROUPS = {
    "dryness": DRYNESS_FEATURES,
    "township history": HISTORY_FEATURES,
    "nearby fires": NEIGHBOUR_FEATURES,
}
WEATHER_PREFIXES = {
    "tmin": "temperature", "tmax": "temperature", "tavg": "temperature",
    "prcp": "precipitation", "vp": "humidity", "swe": "snow", "srad": "solar radiation",
}


def find_group(feature: str) -> str:
    if feature in CALENDAR:
        return "calendar"
    # The engineered features are checked first because prcp_sum30 and tmax_anom30
    # also start like the original weather features.
    for group, columns in ENGINEERED_GROUPS.items():
        if feature in columns:
            return group
    prefix = feature.split("_")[0]
    if prefix in WEATHER_PREFIXES:
        return WEATHER_PREFIXES[prefix]
    raise ValueError(f"Feature {feature!r} does not belong to a known group")


def feature_groups(features: list[str]) -> dict[str, list[str]]:
    """Put every feature into one group. It stops on a feature it doesn't know."""
    groups = {}
    for feature in features:
        group = find_group(feature)
        if group not in groups:
            groups[group] = []
        groups[group].append(feature)
    return groups


def is_alert(scores, cutoff: float) -> np.ndarray:
    """Same rule as the final test: alert when the rounded score is at or above the cutoff."""
    return np.round(np.asarray(scores, dtype=float), TIE_DECIMALS) >= cutoff


def score_metrics(y, scores, cutoff: float | None) -> dict:
    metrics = {"average_precision": average_precision_score(y, scores), "roc_auc": roc_auc_score(y, scores)}
    if cutoff is not None:
        alert = is_alert(scores, cutoff)
        metrics["alerts"] = int(alert.sum())
        metrics["hits"] = int(y[alert].sum())
    return metrics


def shuffle_groups(model, X: pd.DataFrame, y, groups: dict, *, cutoff: float | None = None,
                   n_repeats: int = 10, seed: int = 0) -> pd.DataFrame:
    """Score the model again after shuffling one feature group at a time.

    The same row order is used for every column of the group, so the columns
    still agree with each other but no longer belong to the right row. If the
    result gets much worse, the model relied on that group. With ``cutoff`` the
    table also has the alerts sent and the reports caught.
    """
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        raise ValueError("Both classes are needed")
    rng = np.random.default_rng(seed)
    first = {"group": "not shuffled", "n_features": X.shape[1]}
    first.update(score_metrics(y, model.predict_proba(X)[:, 1], cutoff))
    rows = [first]
    for group, columns in groups.items():
        repeats = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            order = rng.permutation(len(X))
            shuffled[columns] = X[columns].to_numpy()[order]
            repeats.append(score_metrics(y, model.predict_proba(shuffled)[:, 1], cutoff))
        repeats = pd.DataFrame(repeats)
        row = {"group": group, "n_features": len(columns)}
        for name in repeats.columns:
            row[name] = repeats[name].mean()
            row[name + "_sd"] = repeats[name].std()
        rows.append(row)
    return pd.DataFrame(rows)


def swap_groups(model, rows: pd.DataFrame, reference: pd.DataFrame, groups: dict, *,
                n_reference: int = 100, seed: int = 0) -> pd.DataFrame:
    """Score each row again as if one feature group looked typical.

    The group's values are replaced by those of a randomly picked reference
    row, the model scores the row again, and this is averaged over
    ``n_reference`` picks. ``score`` minus the typical score is how much that
    group pushed this row's score up or down.
    """
    rng = np.random.default_rng(seed)
    picks = reference.iloc[rng.choice(len(reference), size=n_reference, replace=False)]
    result = pd.DataFrame({"score": model.predict_proba(rows)[:, 1]}, index=rows.index)
    for group, columns in groups.items():
        total = np.zeros(len(rows))
        for i in range(n_reference):
            changed = rows.copy()
            for column in columns:
                changed[column] = picks[column].iloc[i]
            total += model.predict_proba(changed)[:, 1]
        result[f"typical {group}"] = total / n_reference
    return result


def summarise_swaps(swapped: pd.DataFrame, groups: dict, cutoff: float) -> pd.DataFrame:
    """How far each group moved the scores of these rows, and how often it decided the alert.

    ``share_decided`` is the share of rows where the alert would be different
    (sent instead of not sent, or the other way) if that group looked typical.
    """
    alert = is_alert(swapped["score"], cutoff)
    rows = []
    for group in groups:
        typical = swapped[f"typical {group}"]
        rows.append({
            "group": group, "n_rows": len(swapped), "mean_score": swapped["score"].mean(),
            "mean_score_if_typical": typical.mean(), "mean_change": (swapped["score"] - typical).mean(),
            "share_decided": float((alert != is_alert(typical, cutoff)).mean()),
        })
    return pd.DataFrame(rows)


def logistic_coefficients_by_group(pipeline, features: list[str], groups: dict) -> pd.DataFrame:
    """Size of the logistic regression coefficients in each group (features are standardized).

    Correlated features share weight and can take opposite signs. Because of
    this the table has both the sum of sizes and the plain sum.
    """
    coefficients = pd.Series(pipeline.named_steps["model"].coef_.ravel(), index=features)
    rows = []
    for group, columns in groups.items():
        part = coefficients[columns]
        rows.append({"group": group, "n_features": len(columns), "sum_of_sizes": part.abs().sum(),
                     "plain_sum": part.sum(), "largest_feature": part.abs().idxmax()})
    return pd.DataFrame(rows).sort_values("sum_of_sizes", ascending=False)


def tree_first_split(tree, features: list[str]) -> dict:
    """The feature and threshold at the top of a fitted decision tree."""
    return {"feature": features[tree.tree_.feature[0]], "threshold": float(tree.tree_.threshold[0])}

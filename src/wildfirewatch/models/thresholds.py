from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve


def candidate_thresholds(n: int = 99) -> np.ndarray:
    return np.linspace(0.01, 0.99, n)


def select_threshold_max_f1(
    y_true,
    y_prob,
    *,
    thresholds: np.ndarray | None = None,
) -> dict[str, float]:
    """Choose a decision threshold on validation labels only (maximum F1).

    By default, consider every distinct validation probability, including
    scores below 0.01. The precision-recall curve avoids rescoring all rows
    separately for every candidate. Ties select the lowest threshold.
    Explicit thresholds retain the caller's candidate order.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    if thresholds is None:
        precision, recall, candidates = precision_recall_curve(y_true, y_prob)
        denominator = precision[:-1] + recall[:-1]
        scores = np.divide(
            2 * precision[:-1] * recall[:-1],
            denominator,
            out=np.zeros_like(denominator),
            where=denominator > 0,
        )
        grid = candidates[[int(np.argmax(scores))]]
    else:
        grid = np.asarray(thresholds, dtype=float)
    best = {"threshold": 0.5, "f1": -1.0, "precision": 0.0, "recall": 0.0, "criterion": "max_f1"}
    for threshold in grid:
        pred = (y_prob >= threshold).astype(int)
        f1 = float(f1_score(y_true, pred, zero_division=0))
        if f1 > best["f1"]:
            tp = int(((pred == 1) & (y_true == 1)).sum())
            fp = int(((pred == 1) & (y_true == 0)).sum())
            fn = int(((pred == 0) & (y_true == 1)).sum())
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            best = {
                "threshold": float(threshold),
                "f1": f1,
                "precision": float(precision),
                "recall": float(recall),
                "criterion": "max_f1",
            }
    return best

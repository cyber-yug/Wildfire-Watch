from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve


def reliability_table(y_true, y_prob, n_bins: int = 10) -> pd.DataFrame:
    frac_pos, mean_pred = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="quantile"
    )
    return pd.DataFrame({"mean_predicted": mean_pred, "fraction_positive": frac_pos})


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        # Include probability 1.0 in the final bin, without double-counting
        # the shared boundaries of the earlier half-open bins.
        upper = y_prob <= bins[i + 1] if i == n_bins - 1 else y_prob < bins[i + 1]
        mask = (y_prob >= bins[i]) & upper
        if not mask.any():
            continue
        ece += mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def undo_balanced_weighting(probability, train_rate: float) -> np.ndarray:
    """Map scores from a ``class_weight='balanced'`` model back to the training report rate.

    Balanced weights train the model as if half the rows were reports.
    Multiplying the odds by ``train_rate / (1 - train_rate)`` undoes that,
    using the training rate only. This is exact for a decision tree leaf
    (its weighted share) and approximate for averaged or regularized models.
    """
    if not 0 < train_rate < 1:
        raise ValueError("train_rate must be between 0 and 1")
    p = np.clip(np.asarray(probability, dtype=float), 1e-12, 1 - 1e-12)
    odds = p / (1 - p) * train_rate / (1 - train_rate)
    return odds / (1 + odds)


def brier_check(validation: pd.DataFrame, train_rate: float, weighted_models: set[str]) -> pd.DataFrame:
    """Raw Brier, Brier after undoing balanced weighting, and an always-the-training-rate reference.

    ``validation`` needs ``model``, ``reported_next_day`` and ``probability``.
    Models not in ``weighted_models`` are left as they are.
    """
    rows = []
    for model, group in validation.groupby("model"):
        y = group["reported_next_day"].to_numpy(dtype=float)
        p = group["probability"].to_numpy(dtype=float)
        corrected = undo_balanced_weighting(p, train_rate) if model in weighted_models else p
        constant = float(np.mean((train_rate - y) ** 2))
        brier_corrected = float(np.mean((corrected - y) ** 2))
        rows.append({
            "model": model, "class_weight_balanced": model in weighted_models,
            "actual_rate": float(y.mean()), "mean_score": float(p.mean()),
            "brier": float(np.mean((p - y) ** 2)), "mean_corrected_score": float(corrected.mean()),
            "brier_corrected": brier_corrected, "brier_always_training_rate": constant,
            "brier_skill_vs_training_rate": 1 - brier_corrected / constant,
        })
    return pd.DataFrame(rows)

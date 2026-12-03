from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin


class SeasonalPriorBaseline(BaseEstimator, ClassifierMixin):
    """Month-specific positive rates estimated from training labels only.

    ``fit`` must be called on the training split. Validation and test rows are
    scored with those frozen month rates (unknown months fall back to the
    training global rate).
    """

    def __init__(self):
        self.month_rates_: dict[int, float] = {}
        self.global_rate_: float = 0.0
        self.n_train_: int = 0
        self.classes_ = np.array([0, 1])

    def fit(self, X: pd.DataFrame, y: pd.Series):
        if "month" not in getattr(X, "columns", []):
            raise ValueError("SeasonalPriorBaseline requires a 'month' column in X")
        frame = pd.DataFrame({"month": np.asarray(X["month"]), "y": np.asarray(y).astype(int)})
        self.month_rates_ = {int(k): float(v) for k, v in frame.groupby("month")["y"].mean().items()}
        self.global_rate_ = float(np.mean(frame["y"]))
        self.n_train_ = int(len(frame))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        rates = X["month"].map(self.month_rates_).fillna(self.global_rate_).to_numpy(dtype=float)
        return np.column_stack([1 - rates, rates])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

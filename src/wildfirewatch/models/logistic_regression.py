from __future__ import annotations

from typing import Any

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from wildfirewatch.models.input import project_seed
from wildfirewatch.utils.paths import model_config

# StandardScaler lives in this Pipeline so it is fitted only when .fit() is
# called on training rows. Tree models do not use this scaler.


def build_logistic_regression(overrides: dict[str, Any] | None = None) -> Pipeline:
    cfg = dict(model_config()["logistic_regression"])
    if overrides:
        cfg.update(overrides)
    class_weight = cfg.get("class_weight", model_config().get("class_weight", "balanced"))
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=cfg["C"],
                    max_iter=cfg["max_iter"],
                    solver=cfg["solver"],
                    class_weight=class_weight,
                    random_state=project_seed(),
                ),
            ),
        ]
    )

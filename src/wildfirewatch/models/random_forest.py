from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier

from wildfirewatch.models.input import project_seed
from wildfirewatch.utils.paths import model_config

# No scaling for the forest: tree splits don't change under scaling, so a
# scaler would only add an extra step without affecting the model.


def build_random_forest(overrides: dict[str, Any] | None = None) -> RandomForestClassifier:
    cfg = dict(model_config()["random_forest"])
    if overrides:
        cfg.update(overrides)
    return RandomForestClassifier(
        n_estimators=cfg["n_estimators"],
        max_depth=cfg["max_depth"],
        min_samples_leaf=cfg["min_samples_leaf"],
        n_jobs=cfg["n_jobs"],
        class_weight=cfg.get("class_weight", "balanced"),
        random_state=project_seed(),
    )

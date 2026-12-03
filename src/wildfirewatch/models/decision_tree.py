from __future__ import annotations

from typing import Any

from sklearn.tree import DecisionTreeClassifier

from wildfirewatch.models.input import project_seed
from wildfirewatch.utils.paths import model_config

# Tree splits are invariant to monotone feature scaling; do not wrap in a scaler.


def build_decision_tree(overrides: dict[str, Any] | None = None) -> DecisionTreeClassifier:
    cfg = dict(model_config()["decision_tree"])
    if overrides:
        cfg.update(overrides)
    return DecisionTreeClassifier(
        max_depth=cfg["max_depth"],
        min_samples_leaf=cfg["min_samples_leaf"],
        class_weight=cfg.get("class_weight", "balanced"),
        random_state=project_seed(),
    )

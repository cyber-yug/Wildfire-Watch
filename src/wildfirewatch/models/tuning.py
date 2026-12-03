from __future__ import annotations

from copy import deepcopy
from itertools import product
from typing import Any, Callable

import pandas as pd

from wildfirewatch.evaluation.metrics import classification_metrics
from wildfirewatch.models.decision_tree import build_decision_tree
from wildfirewatch.models.input import modeling_target_name
from wildfirewatch.models.logistic_regression import build_logistic_regression
from wildfirewatch.models.random_forest import build_random_forest
from wildfirewatch.utils.paths import model_config

# Small grids: temporal validation only, no row-level CV, no test-set use.
DEFAULT_SEARCH_SPACES: dict[str, dict[str, list[Any]]] = {
    "logistic_regression": {
        "C": [0.1, 1.0, 10.0],
        "class_weight": ["balanced", None],
    },
    "decision_tree": {
        "max_depth": [4, 8, 12],
        "min_samples_leaf": [50, 100, 200],
        "class_weight": ["balanced"],
    },
    "random_forest": {
        "n_estimators": [100, 300],
        "max_depth": [8, 16],
        "min_samples_leaf": [20, 50],
        "class_weight": ["balanced"],
    },
}

FACTORY: dict[str, Callable[..., Any]] = {
    "logistic_regression": build_logistic_regression,
    "decision_tree": build_decision_tree,
    "random_forest": build_random_forest,
}

SELECTION_METRIC = "average_precision"


def search_spaces() -> dict[str, dict[str, list[Any]]]:
    cfg = model_config().get("tuning", {}).get("grids")
    return deepcopy(cfg) if cfg else deepcopy(DEFAULT_SEARCH_SPACES)


def _expand_grid(space: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(space)
    values = [space[key] for key in keys]
    return [dict(zip(keys, combo)) for combo in product(*values)]


def score_estimator_on_validation(
    estimator,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    features: list[str],
    *,
    target: str | None = None,
    metric: str = SELECTION_METRIC,
) -> float:
    """Fit on training rows only; score a threshold-independent metric on validation."""
    target = target or modeling_target_name()
    fitted = estimator.fit(train[features], train[target].astype(int))
    proba = fitted.predict_proba(validation[features])[:, 1]
    metrics = classification_metrics(validation[target], proba, threshold_dependent=False)
    return float(metrics[metric])


def select_hyperparameters(
    name: str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    features: list[str],
    *,
    target: str | None = None,
    space: dict[str, list[Any]] | None = None,
    metric: str = SELECTION_METRIC,
) -> dict[str, Any]:
    if "test" in train["split"].unique() or "test" in validation["split"].unique():
        raise ValueError("Hyperparameter search must not receive the test split")
    if name not in FACTORY:
        raise KeyError(f"No tuning factory for {name!r}")
    space = space or search_spaces().get(name, {})
    candidates = _expand_grid(space) or [{}]
    best: dict[str, Any] | None = None
    for params in candidates:
        estimator = FACTORY[name](params)
        score = score_estimator_on_validation(
            estimator, train, validation, features, target=target, metric=metric
        )
        record = {"params": params, "metric": metric, "validation_score": score}
        if best is None or score > best["validation_score"]:
            best = record
    assert best is not None
    return best

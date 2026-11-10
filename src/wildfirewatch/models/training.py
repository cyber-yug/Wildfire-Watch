from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import yaml

from wildfirewatch.evaluation.validation import temporal_split
from wildfirewatch.features.dataset_builder import feature_columns
from wildfirewatch.models.baseline import SeasonalPriorBaseline
from wildfirewatch.models.decision_tree import build_decision_tree
from wildfirewatch.models.input import (
    CLASS_WEIGHT_NOTE,
    TEST_SET_POLICY,
    assert_split_counts,
    default_dataset_path,
    default_feature_list_path,
    load_approved_features,
    modeling_target_name,
    project_seed,
    split_counts,
    validate_modeling_frame,
)
from wildfirewatch.models.logistic_regression import build_logistic_regression
from wildfirewatch.models.random_forest import build_random_forest
from wildfirewatch.models.tuning import SELECTION_METRIC, select_hyperparameters
from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import model_config, project_config, resolve_path, to_project_relative
from wildfirewatch.utils.reproducibility import set_seed

logger = get_logger(__name__)


def _model_dir(explicit: Path | None = None) -> Path:
    path = Path(explicit) if explicit is not None else resolve_path(project_config()["paths"]["models"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def _metadata_dir(explicit: Path | None = None) -> Path:
    path = Path(explicit) if explicit is not None else resolve_path(project_config()["paths"]["model_metadata"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_feature_list(dataset: pd.DataFrame, features: list[str] | None = None) -> list[str]:
    if features is not None:
        return list(features)
    feature_path = default_feature_list_path()
    if feature_path.is_file():
        approved = load_approved_features(feature_path)
        missing = [col for col in approved if col not in dataset.columns]
        if missing:
            raise ValueError(f"Approved features missing from dataset: {missing}")
        return approved
    return feature_columns(dataset)


def prepare_training_frame(
    dataset: pd.DataFrame,
    *,
    features: list[str] | None = None,
    check_expected_counts: bool = True,
) -> tuple[pd.DataFrame, list[str], str, dict[str, pd.DataFrame], pd.DataFrame]:
    target = modeling_target_name()
    feature_list = resolve_feature_list(dataset, features)
    validate_modeling_frame(dataset, feature_list, target=target)
    counts = assert_split_counts(dataset, target=target) if check_expected_counts else split_counts(dataset, target=target)
    splits = temporal_split(dataset)
    train = splits["train"]
    if train.empty:
        raise ValueError("Training split is empty")
    validate_modeling_frame(train, feature_list, target=target)
    return dataset, feature_list, target, splits, counts


def _estimator_map(overrides: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    overrides = overrides or {}
    return {
        "baseline": SeasonalPriorBaseline(),
        "logistic_regression": build_logistic_regression(overrides.get("logistic_regression")),
        "decision_tree": build_decision_tree(overrides.get("decision_tree")),
        "random_forest": build_random_forest(overrides.get("random_forest")),
    }


def train_all_models(
    dataset: pd.DataFrame,
    seed: int | None = None,
    *,
    features: list[str] | None = None,
    check_expected_counts: bool = True,
    overwrite: bool = False,
    persist: bool = True,
    model_dir: Path | None = None,
    metadata_dir: Path | None = None,
    tune: bool = False,
    estimator_overrides: dict[str, dict[str, Any]] | None = None,
) -> dict:
    seed = int(seed if seed is not None else project_seed())
    set_seed(seed)
    _, feature_list, target, splits, counts = prepare_training_frame(
        dataset,
        features=features,
        check_expected_counts=check_expected_counts,
    )
    train = splits["train"]
    validation = splits["validation"]
    if "test" in train["split"].unique():
        raise ValueError("Training frame includes test rows")

    dest_models = _model_dir(model_dir)
    dest_meta = _metadata_dir(metadata_dir)
    if persist and not overwrite:
        existing = sorted(dest_models.glob("*.joblib"))
        if existing:
            raise FileExistsError(
                f"Trained models already exist in {dest_models}. Pass overwrite=True or --overwrite."
            )

    selected: dict[str, Any] = {}
    if tune:
        logger.info("Selecting hyperparameters on the validation period (%s)", SELECTION_METRIC)
        for name in ("logistic_regression", "decision_tree", "random_forest"):
            selected[name] = select_hyperparameters(
                name, train, validation, feature_list, target=target
            )
        estimator_overrides = {
            **(estimator_overrides or {}),
            **{name: spec["params"] for name, spec in selected.items()},
        }

    estimators = _estimator_map(estimator_overrides)
    X_train, y_train = train[feature_list], train[target].astype(int)
    fitted: dict[str, Any] = {}
    for name, estimator in estimators.items():
        logger.info("Training %s on %s rows / %s features (train only)", name, len(train), len(feature_list))
        estimator.fit(X_train, y_train)
        fitted[name] = estimator
        if persist:
            payload = {
                "model": estimator,
                "features": feature_list,
                "target": target,
                "random_seed": seed,
                "class_weight_note": CLASS_WEIGHT_NOTE,
            }
            joblib.dump(payload, dest_models / f"{name}.joblib")

    metadata = {
        "random_seed": seed,
        "dataset": to_project_relative(default_dataset_path()),
        "feature_list": to_project_relative(default_feature_list_path()),
        "target": target,
        "features": feature_list,
        "n_features": len(feature_list),
        "split_counts": counts.to_dict(orient="records"),
        "class_weight": model_config().get("class_weight"),
        "class_weight_note": CLASS_WEIGHT_NOTE,
        "test_set_policy": TEST_SET_POLICY,
        "threshold_selection": {
            "criterion": model_config().get("threshold", {}).get("selection", "max_f1"),
            "split": "validation",
            "fixed_threshold": model_config().get("threshold", {}).get("default", 0.5),
        },
        "baseline_config": model_config().get("baseline"),
        "hyperparameters": {
            "logistic_regression": model_config()["logistic_regression"]
            | ((estimator_overrides or {}).get("logistic_regression") or {}),
            "decision_tree": model_config()["decision_tree"]
            | ((estimator_overrides or {}).get("decision_tree") or {}),
            "random_forest": model_config()["random_forest"]
            | ((estimator_overrides or {}).get("random_forest") or {}),
        },
        "tuning": {
            "ran": bool(tune),
            "metric": SELECTION_METRIC if tune else None,
            "selected": selected,
        },
        "model_config_snapshot": model_config(),
    }
    if persist:
        pd.Series(feature_list, name="feature").to_csv(dest_meta / "feature_list.csv", index=False)
        (dest_meta / "training_metadata.json").write_text(
            json.dumps(metadata, indent=2, default=str), encoding="utf-8"
        )
        (dest_meta / "model_config_snapshot.yaml").write_text(
            yaml.safe_dump(model_config(), sort_keys=False), encoding="utf-8"
        )
    return {
        "models": fitted,
        "features": feature_list,
        "splits": splits,
        "metadata": metadata,
        "seed": seed,
    }

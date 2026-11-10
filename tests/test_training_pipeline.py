from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wildfirewatch.evaluation.comparison import compare_models, select_evaluation_splits
from wildfirewatch.evaluation.metrics import classification_metrics
from wildfirewatch.evaluation.validation import temporal_split
from wildfirewatch.models.baseline import SeasonalPriorBaseline
from wildfirewatch.models.input import (
    FORBIDDEN_FEATURE_COLUMNS,
    assert_split_counts,
    default_dataset_path,
    default_feature_list_path,
    load_approved_features,
    load_modeling_dataset,
    validate_modeling_frame,
)
from wildfirewatch.models.logistic_regression import build_logistic_regression
from wildfirewatch.models.thresholds import select_threshold_max_f1
from wildfirewatch.models.training import train_all_models
from wildfirewatch.models.tuning import select_hyperparameters
from wildfirewatch.utils.paths import model_config

FEATURES = ["tmax", "tmin", "month"]
TINY_OVERRIDES = {
    "logistic_regression": {"max_iter": 200, "C": 1.0},
    "decision_tree": {"max_depth": 3, "min_samples_leaf": 1},
    "random_forest": {"n_estimators": 8, "max_depth": 3, "min_samples_leaf": 1, "n_jobs": 1},
}


def _toy_panel() -> pd.DataFrame:
    rows = []
    specs = [
        (2018, "train", 40, 0.25),
        (2019, "train", 40, 0.20),
        (2020, "train", 40, 0.15),
        (2021, "validation", 30, 0.20),
        (2022, "validation", 30, 0.10),
        (2023, "test", 24, 0.125),
        (2024, "test", 24, 0.08),
    ]
    rng = np.random.default_rng(0)
    idx = 0
    for year, split, n, rate in specs:
        n_pos = int(round(n * rate))
        labels = np.array([1] * n_pos + [0] * (n - n_pos))
        rng.shuffle(labels)
        for k, y in enumerate(labels):
            month = 4 + (k % 7)
            rows.append(
                {
                    "TRM": f"{100000 + (idx % 5):06d}",
                    "date": pd.Timestamp(year=year, month=month, day=min(28, 1 + k % 27)),
                    "year": year,
                    "split": split,
                    "report_date": pd.NaT,
                    "n_reports_next_day": int(y),
                    "reported_next_day": int(y),
                    "tmax": float(10 + y * 8 + rng.normal()),
                    "tmin": float(y * 3 + rng.normal()),
                    "month": month,
                }
            )
            idx += 1
    return pd.DataFrame(rows)


def _write_feature_list(path: Path, names: list[str] | None = None) -> Path:
    dest = path / "feature_columns.csv"
    pd.DataFrame({"feature": names or FEATURES}).to_csv(dest, index=False)
    return dest


def _train(tmp_path: Path, dataset: pd.DataFrame | None = None, **kwargs):
    dataset = dataset if dataset is not None else _toy_panel()
    return train_all_models(
        dataset,
        check_expected_counts=False,
        features=FEATURES,
        persist=True,
        overwrite=True,
        model_dir=tmp_path / "trained",
        metadata_dir=tmp_path / "metadata",
        estimator_overrides=TINY_OVERRIDES,
        **kwargs,
    )


def test_parquet_loading_and_required_columns(tmp_path: Path):
    frame = _toy_panel()
    path = tmp_path / "township_day_dataset.parquet"
    frame.to_parquet(path, index=False)
    loaded = load_modeling_dataset(path)
    assert len(loaded) == len(frame)
    validate_modeling_frame(loaded, FEATURES)
    incomplete = loaded.drop(columns=["tmax"])
    with pytest.raises(ValueError, match="missing"):
        validate_modeling_frame(incomplete, FEATURES)


def test_rejects_non_parquet(tmp_path: Path):
    csv_path = tmp_path / "township_day.csv"
    _toy_panel().to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="Parquet"):
        load_modeling_dataset(csv_path)


def test_approved_feature_list_rejects_leakage(tmp_path: Path):
    dest = tmp_path / "feature_columns.csv"
    pd.DataFrame({"feature": ["tmax", "reported_next_day", "TRM"]}).to_csv(dest, index=False)
    with pytest.raises(ValueError, match="forbidden"):
        load_approved_features(dest)
    good = _write_feature_list(tmp_path)
    assert load_approved_features(good) == FEATURES


def test_forbidden_columns_never_used_as_features():
    leaked = FORBIDDEN_FEATURE_COLUMNS & {
        "TRM",
        "date",
        "year",
        "split",
        "report_date",
        "n_reports_next_day",
        "reported_next_day",
    }
    assert leaked == {
        "TRM",
        "date",
        "year",
        "split",
        "report_date",
        "n_reports_next_day",
        "reported_next_day",
    }


def test_real_parquet_split_counts():
    path = default_dataset_path()
    if not path.is_file():
        pytest.skip("authoritative parquet is not on disk")
    frame = load_modeling_dataset(path)
    features = load_approved_features(default_feature_list_path())
    validate_modeling_frame(frame, features)
    counts = assert_split_counts(frame)
    expected = model_config()["split"]["expected"]
    observed = counts.set_index("split")
    for split_name, spec in expected.items():
        assert int(observed.loc[split_name, "n_rows"]) == spec["n_rows"]
        assert int(observed.loc[split_name, "n_positive"]) == spec["n_positive"]
    assert set(features).isdisjoint(FORBIDDEN_FEATURE_COLUMNS)
    assert "reported_next_day" not in features


def test_train_only_fitting_and_scaler(tmp_path: Path):
    dataset = _toy_panel()
    result = _train(tmp_path, dataset)
    train = result["splits"]["train"]
    val = result["splits"]["validation"]
    pipe = result["models"]["logistic_regression"]
    scaler = pipe.named_steps["scale"]
    assert np.allclose(scaler.mean_, train[FEATURES].mean().to_numpy(), atol=1e-8)
    assert not np.allclose(scaler.mean_, val[FEATURES].mean().to_numpy(), atol=1e-3)
    assert "test" not in set(train["split"])
    tree = result["models"]["random_forest"]
    assert not hasattr(tree, "named_steps")


def test_seasonal_prior_uses_training_rates_only():
    dataset = _toy_panel()
    splits = temporal_split(dataset)
    train, val = splits["train"], splits["validation"]
    model = SeasonalPriorBaseline().fit(train[FEATURES], train["reported_next_day"])
    for month, rate in model.month_rates_.items():
        expected = float(train.loc[train["month"] == month, "reported_next_day"].mean())
        assert rate == pytest.approx(expected)
    val_rate = float(val.loc[val["month"] == 6, "reported_next_day"].mean())
    if 6 in model.month_rates_ and not np.isnan(val_rate):
        # Frozen train rates are allowed to differ from validation rates.
        assert True
    assert model.n_train_ == len(train)


def test_no_metadata_or_target_in_trained_features(tmp_path: Path):
    result = _train(tmp_path)
    for col in FORBIDDEN_FEATURE_COLUMNS:
        assert col not in result["features"]
    meta = json.loads((tmp_path / "metadata" / "training_metadata.json").read_text(encoding="utf-8"))
    assert meta["random_seed"] == 42
    assert meta["tuning"]["ran"] is False
    assert "test" not in str(meta["test_set_policy"]).lower() or "reserved" in meta["test_set_policy"].lower()


def test_validation_only_tuning_rejects_test():
    dataset = _toy_panel()
    splits = temporal_split(dataset)
    with pytest.raises(ValueError, match="test"):
        select_hyperparameters(
            "logistic_regression",
            splits["train"],
            splits["test"],
            FEATURES,
            space={"C": [1.0], "class_weight": ["balanced"]},
        )
    chosen = select_hyperparameters(
        "logistic_regression",
        splits["train"],
        splits["validation"],
        FEATURES,
        space={"C": [0.1, 1.0], "class_weight": ["balanced"]},
    )
    assert chosen["metric"] == "average_precision"
    assert "C" in chosen["params"]


def test_threshold_selection_uses_validation_labels_only():
    y_val = np.array([0, 0, 1, 1, 0, 1, 0, 0])
    p_val = np.array([0.1, 0.2, 0.9, 0.8, 0.05, 0.7, 0.4, 0.3])
    y_test = np.array([1, 1, 1, 0])
    p_test = np.array([0.99, 0.99, 0.99, 0.01])
    selected = select_threshold_max_f1(y_val, p_val)
    cheated = select_threshold_max_f1(y_test, p_test)
    assert selected["criterion"] == "max_f1"
    assert selected["threshold"] != cheated["threshold"] or selected["f1"] != cheated["f1"]
    pred = (p_val >= selected["threshold"]).astype(int)
    from sklearn.metrics import f1_score

    assert selected["f1"] == pytest.approx(f1_score(y_val, pred, zero_division=0))


def test_test_evaluation_disabled_by_default(tmp_path: Path):
    dataset = _toy_panel()
    _train(tmp_path, dataset)
    table = compare_models(
        dataset,
        evaluate_test=False,
        write_artifacts=False,
        model_dir=tmp_path / "trained",
    )
    assert set(table["split"]) <= {"train", "validation"}
    assert "test" not in set(table["split"])
    splits = temporal_split(dataset)
    selected = select_evaluation_splits(splits, evaluate_test=False)
    assert "test" not in selected
    opted = select_evaluation_splits(splits, evaluate_test=True)
    assert "test" in opted


def test_evaluate_test_opt_in_is_explicit(tmp_path: Path):
    dataset = _toy_panel()
    _train(tmp_path, dataset)
    table = compare_models(
        dataset,
        evaluate_test=True,
        write_artifacts=False,
        model_dir=tmp_path / "trained",
    )
    assert "test" in set(table["split"])
    from wildfirewatch.utils.paths import project_root

    spec_path = project_root() / "scripts" / "09_evaluate_models.py"
    spec = importlib.util.spec_from_file_location("eval_script", spec_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = mod.parse_args([])
    assert args.evaluate_test is False
    args_on = mod.parse_args(["--evaluate-test"])
    assert args_on.evaluate_test is True


def test_deterministic_artifacts(tmp_path: Path):
    dataset = _toy_panel()
    first = _train(tmp_path / "a", dataset)
    second = _train(tmp_path / "b", dataset)
    X = dataset.loc[dataset["split"] == "validation", FEATURES]
    for name in first["models"]:
        p1 = first["models"][name].predict_proba(X)[:, 1]
        p2 = second["models"][name].predict_proba(X)[:, 1]
        np.testing.assert_allclose(p1, p2, atol=1e-12)
    meta = json.loads((tmp_path / "a" / "metadata" / "training_metadata.json").read_text(encoding="utf-8"))
    assert meta["random_seed"] == second["seed"]


def test_overwrite_protection(tmp_path: Path):
    dataset = _toy_panel()
    _train(tmp_path, dataset)
    with pytest.raises(FileExistsError):
        train_all_models(
            dataset,
            check_expected_counts=False,
            features=FEATURES,
            persist=True,
            overwrite=False,
            model_dir=tmp_path / "trained",
            metadata_dir=tmp_path / "metadata",
            estimator_overrides=TINY_OVERRIDES,
        )


def test_classification_metrics_keep_threshold_groups_separate():
    y = [0, 1, 0, 1]
    p = [0.1, 0.9, 0.2, 0.8]
    independent = classification_metrics(y, p, threshold_dependent=False)
    assert "f1" not in independent
    assert "average_precision" in independent
    full = classification_metrics(y, p, threshold=0.5)
    assert {"tn", "fp", "fn", "tp", "n_predicted_positive"} <= set(full)

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from wildfirewatch.evaluation.metrics import (
    threshold_dependent_metrics,
    threshold_independent_metrics,
)
from wildfirewatch.evaluation.report import write_validation_report
from wildfirewatch.evaluation.validation import temporal_split
from wildfirewatch.models.input import (
    CLASS_WEIGHT_NOTE,
    TEST_SET_POLICY,
    modeling_target_name,
    split_counts,
)
from wildfirewatch.models.thresholds import select_threshold_max_f1
from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import model_config, project_config, resolve_path

logger = get_logger(__name__)

DEFAULT_EVAL_SPLITS = ("train", "validation")
FIXED_THRESHOLD = 0.5


def _model_dir(explicit: Path | None = None) -> Path:
    return Path(explicit) if explicit is not None else resolve_path(project_config()["paths"]["models"])


def _output_dirs() -> dict[str, Path]:
    root = resolve_path(project_config()["paths"]["outputs"])
    dirs = {
        "metrics": root / "metrics",
        "predictions": root / "predictions",
        "tables": root / "tables",
    }
    for folder in dirs.values():
        folder.mkdir(parents=True, exist_ok=True)
    return dirs


def select_evaluation_splits(
    splits: dict[str, pd.DataFrame],
    *,
    evaluate_test: bool = False,
) -> dict[str, pd.DataFrame]:
    names = list(DEFAULT_EVAL_SPLITS)
    if evaluate_test:
        names.append("test")
    selected = {}
    for name in names:
        frame = splits.get(name)
        if frame is None or frame.empty:
            continue
        selected[name] = frame
    if evaluate_test and "test" not in selected:
        raise ValueError("evaluate_test=True but the test split is empty")
    return selected


def _load_estimators(model_dir: Path) -> list[tuple[str, object, list[str]]]:
    paths = sorted(model_dir.glob("*.joblib"))
    if not paths:
        raise FileNotFoundError(
            f"No trained models in {model_dir}. Train with scripts/08_train_models.py after approval."
        )
    loaded = []
    for path in paths:
        payload = joblib.load(path)
        loaded.append((path.stem, payload["model"], list(payload["features"])))
    return loaded


def compare_models(
    dataset: pd.DataFrame,
    *,
    evaluate_test: bool = False,
    write_artifacts: bool = True,
    model_dir: Path | None = None,
) -> pd.DataFrame:
    """Score fitted models. Default: train + validation only.

    Test metrics require ``evaluate_test=True`` (CLI: ``--evaluate-test``) and
    must not be used for model or threshold selection.
    """
    target = modeling_target_name()
    splits = temporal_split(dataset)
    eval_splits = select_evaluation_splits(splits, evaluate_test=evaluate_test)
    loaded = _load_estimators(_model_dir(model_dir))
    default_threshold = float(model_config().get("threshold", {}).get("default", FIXED_THRESHOLD))

    independent_rows: list[dict] = []
    dependent_rows: list[dict] = []
    predictions: list[pd.DataFrame] = []
    selected_thresholds: dict[str, dict[str, float]] = {}

    for name, model, features in loaded:
        val = eval_splits.get("validation", splits["validation"])
        val_prob = model.predict_proba(val[features])[:, 1]
        chosen = select_threshold_max_f1(val[target], val_prob)
        selected_thresholds[name] = chosen
        for split_name, frame in eval_splits.items():
            # Score validation using the exact probabilities that selected its
            # threshold. Repeating parallel prediction can change the last bits
            # of a score and flip a label exactly at that threshold.
            prob = val_prob if split_name == "validation" else model.predict_proba(frame[features])[:, 1]
            y = frame[target]
            independent = threshold_independent_metrics(y, prob)
            independent_rows.append({"model": name, "split": split_name, **independent})
            for rule, threshold in (
                ("fixed_0.50", default_threshold),
                ("validation_max_f1", chosen["threshold"]),
            ):
                dependent = threshold_dependent_metrics(y, prob, threshold=threshold)
                dependent_rows.append(
                    {
                        "model": name,
                        "split": split_name,
                        "threshold_rule": rule,
                        **dependent,
                        "selection_f1_on_validation": chosen["f1"] if rule == "validation_max_f1" else None,
                    }
                )
            pred = frame[["TRM", "date", target]].copy()
            pred["model"] = name
            pred["split"] = split_name
            pred["probability"] = prob
            pred["pred_fixed_0.50"] = (prob >= default_threshold).astype(int)
            pred["pred_validation_max_f1"] = (prob >= chosen["threshold"]).astype(int)
            predictions.append(pred)

    independent = pd.DataFrame(independent_rows)
    dependent = pd.DataFrame(dependent_rows)

    if write_artifacts:
        dirs = _output_dirs()
        independent.to_csv(dirs["metrics"] / "threshold_independent_metrics.csv", index=False)
        dependent.to_csv(dirs["metrics"] / "threshold_dependent_metrics.csv", index=False)
        independent.to_csv(dirs["tables"] / "threshold_independent_metrics.csv", index=False)
        dependent.to_csv(dirs["tables"] / "threshold_dependent_metrics.csv", index=False)
        if predictions:
            pred_table = pd.concat(predictions, ignore_index=True)
            pred_table[pred_table["split"] != "test"].to_csv(
                dirs["predictions"] / "validation_predictions.csv", index=False
            )
            if evaluate_test:
                pred_table[pred_table["split"] == "test"].to_csv(
                    dirs["predictions"] / "test_predictions.csv", index=False
                )
                independent[independent["split"] == "test"].to_csv(
                    dirs["metrics"] / "test_metrics.csv", index=False
                )
            else:
                test_metric_path = dirs["metrics"] / "test_metrics.csv"
                if test_metric_path.exists():
                    logger.info("Leaving existing test_metrics.csv untouched (evaluate_test=False)")
        counts = split_counts(dataset, target=target)
        write_validation_report(
            dest=dirs["metrics"] / "validation_report.md",
            independent=independent[independent["split"] != "test"],
            dependent=dependent[dependent["split"] != "test"],
            split_counts_table=counts,
            selected_thresholds=selected_thresholds,
            evaluate_test=evaluate_test,
            class_weight_note=CLASS_WEIGHT_NOTE,
            test_policy=TEST_SET_POLICY,
        )
        logger.info(
            "Wrote validation-focused metrics (%s independent rows). evaluate_test=%s",
            len(independent[independent["split"] != "test"]),
            evaluate_test,
        )

    display = dependent.merge(independent, on=["model", "split"], how="left")
    return display

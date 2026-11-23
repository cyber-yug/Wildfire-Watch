import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from wildfirewatch.visualization.model_plots import (
    _load_validation_metrics,
    normalize_confusion_rows,
    plot_validation_summary,
)


def _write_metrics(folder):
    independent = pd.DataFrame([
        {"model": "decision_tree", "split": "validation", "n_rows": 32528,
         "n_true_positive": 155, "n_true_negative": 32373, "average_precision": .011606},
        # These other splits must not enter any validation plot.
        {"model": "decision_tree", "split": "train", "n_rows": 999,
         "n_true_positive": 999, "n_true_negative": 0, "average_precision": 1.0},
        {"model": "decision_tree", "split": "test", "n_rows": 999,
         "n_true_positive": 999, "n_true_negative": 0, "average_precision": 1.0},
    ])
    dependent = pd.DataFrame([
        {"model": "decision_tree", "split": "validation", "threshold_rule": "validation_max_f1",
         "threshold": .871693, "tn": 31515, "fp": 858, "fn": 129, "tp": 26},
        {"model": "decision_tree", "split": "validation", "threshold_rule": "fixed_0.50",
         "threshold": .5, "tn": 19483, "fp": 12890, "fn": 57, "tp": 98},
        {"model": "decision_tree", "split": "test", "threshold_rule": "validation_max_f1",
         "threshold": .5, "tn": 0, "fp": 0, "fn": 0, "tp": 999},
    ])
    independent.to_csv(folder / "threshold_independent_metrics.csv", index=False)
    dependent.to_csv(folder / "threshold_dependent_metrics.csv", index=False)


def test_normalization_uses_actual_class_denominators():
    fractions = normalize_confusion_rows([[31515, 858], [129, 26]])
    np.testing.assert_allclose(fractions.sum(axis=1), [1, 1])
    assert fractions[1, 1] == pytest.approx(26 / 155)
    assert fractions[0, 1] == pytest.approx(858 / 32373)


def test_absent_class_is_undefined_not_zero_recall():
    fractions = normalize_confusion_rows([[9, 1], [0, 0]])
    np.testing.assert_allclose(fractions[0], [.9, .1])
    assert np.isnan(fractions[1]).all()


def test_plots_use_validation_selected_rule_only(tmp_path):
    _write_metrics(tmp_path)
    independent, dependent = _load_validation_metrics(tmp_path)
    assert independent.loc["decision_tree", "average_precision"] == pytest.approx(.011606)
    assert dependent.loc["decision_tree", "tp"] == 26
    paths = plot_validation_summary(tmp_path, tmp_path / "figures")
    assert set(paths) == {"average_precision", "confusion_counts", "confusion_normalized"}
    for path in paths.values():
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_mismatched_metric_exports_are_rejected(tmp_path):
    _write_metrics(tmp_path)
    path = tmp_path / "threshold_dependent_metrics.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "tp"] = 27
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="do not match"):
        plot_validation_summary(tmp_path, tmp_path / "figures")

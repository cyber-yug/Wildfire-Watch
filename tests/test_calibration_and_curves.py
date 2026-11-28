import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from wildfirewatch.evaluation.calibration import brier_check, undo_balanced_weighting
from wildfirewatch.visualization.model_plots import plot_ranking_curves

TARGET = "reported_next_day"


def test_correction_is_exact_for_a_balanced_tree_leaf():
    # 10 reports and 990 non-reports overall; a leaf holds 2 reports and 48 non-reports.
    n_pos, n_neg, leaf_pos, leaf_neg = 10, 990, 2, 48
    weighted_share = (leaf_pos / n_pos) / (leaf_pos / n_pos + leaf_neg / n_neg)
    corrected = undo_balanced_weighting([weighted_share], n_pos / (n_pos + n_neg))[0]
    assert corrected == pytest.approx(leaf_pos / (leaf_pos + leaf_neg))


def test_correction_needs_a_valid_rate():
    with pytest.raises(ValueError, match="between 0 and 1"):
        undo_balanced_weighting([0.5], 0.0)


def test_brier_check_only_corrects_weighted_models():
    frame = pd.DataFrame({
        "model": ["weighted"] * 4 + ["plain"] * 4,
        TARGET: [0, 0, 0, 1] * 2,
        "probability": [0.5, 0.5, 0.5, 0.9, 0.1, 0.1, 0.1, 0.4],
    })
    result = brier_check(frame, 0.25, {"weighted"}).set_index("model")
    assert result.loc["plain", "brier_corrected"] == pytest.approx(result.loc["plain", "brier"])
    assert result.loc["weighted", "brier_corrected"] < result.loc["weighted", "brier"]
    assert result.loc["weighted", "brier_always_training_rate"] == pytest.approx(np.mean((0.25 - np.array([0, 0, 0, 1])) ** 2))


def predictions(splits=("train", "validation")):
    rng = np.random.default_rng(0)
    rows = []
    for split, year in zip(splits, (2020, 2021, 2023)):
        for model in ("baseline", "decision_tree"):
            for i in range(1, 7):
                for d in range(5):
                    rows.append({"model": model, "split": split, "TRM": f"{i:06d}",
                                 "date": pd.Timestamp(f"{year}-06-0{d + 1}"),
                                 TARGET: int((i + d) % 4 == 0), "probability": rng.uniform()})
    return pd.DataFrame(rows)


def test_ranking_curves_write_a_figure(tmp_path):
    dest = plot_ranking_curves(predictions(), tmp_path / "curves.png")
    assert dest.exists() and dest.stat().st_size > 0


def test_ranking_curves_refuse_test_rows(tmp_path):
    with pytest.raises(ValueError, match="train and validation"):
        plot_ranking_curves(predictions(("train", "validation", "test")), tmp_path / "curves.png")

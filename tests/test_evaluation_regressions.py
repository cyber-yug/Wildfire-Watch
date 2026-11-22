import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score

from wildfirewatch.evaluation.calibration import expected_calibration_error
from wildfirewatch.models.thresholds import select_threshold_max_f1


def test_selects_threshold_below_one_percent():
    selected = select_threshold_max_f1([0, 0, 1, 1], [0.001, 0.002, 0.006, 0.008])
    assert selected["threshold"] == pytest.approx(0.006)
    assert selected["f1"] == pytest.approx(1.0)


def test_threshold_search_matches_exhaustive_scoring():
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=200)
    p = np.round(rng.uniform(0, 0.02, size=200), 4)
    candidates = np.unique(p)
    exhaustive = [f1_score(y, p >= t, zero_division=0) for t in candidates]
    selected = select_threshold_max_f1(y, p)
    assert selected["f1"] == pytest.approx(max(exhaustive))
    assert selected["threshold"] == pytest.approx(candidates[np.argmax(exhaustive)])
    pred = p >= selected["threshold"]
    assert selected["precision"] == pytest.approx(precision_score(y, pred))
    assert selected["recall"] == pytest.approx(recall_score(y, pred))


def test_default_threshold_tie_chooses_lowest():
    # Both thresholds achieve F1=2/3; the lower threshold has higher recall.
    selected = select_threshold_max_f1([1, 0, 0, 1], [0.1, 0.2, 0.3, 0.4])
    assert selected["threshold"] == pytest.approx(0.1)
    assert selected["f1"] == pytest.approx(2 / 3)


def test_explicit_thresholds_keep_caller_order_for_ties():
    selected = select_threshold_max_f1(
        [0, 1], [0.1, 0.9], thresholds=np.array([0.8, 0.2])
    )
    assert selected["threshold"] == pytest.approx(0.8)


def test_equal_probabilities_still_return_valid_metrics():
    selected = select_threshold_max_f1([0, 1, 0], [0.005, 0.005, 0.005])
    assert selected["threshold"] == pytest.approx(0.005)
    assert selected["f1"] == pytest.approx(0.5)


def test_calibration_error_counts_incorrect_certain_prediction():
    assert expected_calibration_error([0], [1.0]) == pytest.approx(1.0)


def test_calibration_error_for_correct_endpoint_predictions():
    assert expected_calibration_error([0, 1], [0.0, 1.0]) == pytest.approx(0.0)


def test_calibration_error_weights_boundaries_once():
    assert expected_calibration_error([0, 1, 0, 1], [0.0, 0.1, 0.9, 1.0]) == pytest.approx(0.45)


def test_evaluation_reuses_threshold_selection_probabilities(monkeypatch, tmp_path):
    from wildfirewatch.evaluation import comparison

    class DriftingModel:
        validation_calls = 0

        def predict_proba(self, X):
            if X.index.tolist() == [2, 3]:
                self.validation_calls += 1
                positive = 0.006
                if self.validation_calls > 1:
                    positive = np.nextafter(positive, 0.0)
                p = np.array([0.001, positive])
            else:
                p = np.array([0.2, 0.8])
            return np.column_stack([1 - p, p])

    frame = pd.DataFrame({
        "TRM": ["100001"] * 4,
        "date": pd.to_datetime(["2020-06-01", "2020-06-02", "2021-06-01", "2021-06-02"]),
        "split": ["train", "train", "validation", "validation"],
        "reported_next_day": [0, 1, 0, 1],
        "month": [6] * 4,
    })
    model = DriftingModel()
    monkeypatch.setattr(comparison, "_load_estimators", lambda _: [("drifting", model, ["month"])])
    result = comparison.compare_models(frame, write_artifacts=False, model_dir=tmp_path)
    row = result.loc[
        (result["split"] == "validation") & (result["threshold_rule"] == "validation_max_f1")
    ].iloc[0]
    assert model.validation_calls == 1
    assert row["f1"] == pytest.approx(1.0)
    assert row["f1"] == pytest.approx(row["selection_f1_on_validation"])

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from wildfirewatch.evaluation.audit import (
    daily_prioritization, historical_predictions, next_day_targets,
    prepare_predictions, reliability_table, threshold_audit,
)


def daily_frame(scores, labels, dates=None):
    n = len(scores)
    return pd.DataFrame({
        "TRM": [f"{i:06}" for i in range(n)],
        "date": pd.to_datetime(dates or ["2021-04-01"] * n),
        "model": "model", "reported_next_day": labels, "probability": scores,
    })


def test_boundary_ties_share_only_remaining_places():
    frame = daily_frame([0.9, 0.5, 0.5, 0.1], [0, 1, 0, 1])
    row = daily_prioritization(frame, (2,)).iloc[0]
    assert row["expected_hits"] == pytest.approx(0.5)
    assert row["precision"] == pytest.approx(0.25)
    assert row["recall"] == pytest.approx(0.25)
    shuffled = daily_prioritization(frame.sample(frac=1, random_state=1), (2,))
    pd.testing.assert_frame_equal(shuffled, daily_prioritization(frame, (2,)))


def test_nearly_equal_scores_follow_documented_rounding():
    frame = daily_frame([0.5, np.nextafter(0.5, 1)], [1, 0])
    row = daily_prioritization(frame, (1,)).iloc[0]
    assert row["expected_hits"] == pytest.approx(0.5)
    assert row["lift_vs_random"] == pytest.approx(1)


def test_no_report_days_stay_in_precision_denominator():
    frame = daily_frame([0.9, 0.1, 0.9, 0.1], [1, 0, 0, 0],
                        ["2021-04-01"] * 2 + ["2021-04-02"] * 2)
    row = daily_prioritization(frame, (1,)).iloc[0]
    assert row["selections"] == 2
    assert row["precision"] == pytest.approx(0.5)
    assert row["recall"] == pytest.approx(1)


def test_random_expectation_uses_each_days_candidate_count():
    frame = daily_frame([0.5] * 6, [1, 0, 1, 1, 0, 0],
                        ["2021-04-01"] * 2 + ["2021-04-02"] * 4)
    row = daily_prioritization(frame, (1,)).iloc[0]
    assert row["expected_hits"] == pytest.approx(1)
    assert row["random_recall"] == pytest.approx(1 / 3)
    assert row["random_precision"] == pytest.approx(0.5)
    assert row["lift_vs_random"] == pytest.approx(1)


def test_zero_positive_period_and_k_above_candidate_count():
    row = daily_prioritization(daily_frame([0.8, 0.2], [0, 0]), (5,)).iloc[0]
    assert row["selections"] == 2
    assert row["precision"] == 0
    assert np.isnan(row["recall"])
    assert np.isnan(row["lift_vs_random"])
    with pytest.raises(ValueError, match="positive integer"):
        daily_prioritization(daily_frame([0.5], [1]), (0,))


def test_next_day_targets_use_calendar_and_collapse_multiple_reports():
    frame = pd.DataFrame({
        "TRM": ["000001"] * 3,
        "date": pd.to_datetime(["2020-02-28", "2021-10-31", "2021-04-01"]),
        "reported_next_day": [1, 1, 0],
    })
    fires = pd.DataFrame({
        "TRM": ["1"] * 4,
        "reported_datetime": ["2020-02-29 12:00:00", "2021-11-01 01:00:00",
                              "2021-11-01 12:00:00", "2021-04-03 12:00:00"],
    })
    result = next_day_targets(frame, fires)
    assert result["rebuilt_target"].tolist() == [1, 1, 0]


def test_historical_ranking_does_not_use_validation_labels():
    train = daily_frame([0.1, 0.2], [1, 0], ["2020-04-01"] * 2)
    val = daily_frame([0.9, 0.8], [0, 1])
    result = historical_predictions(train, val)
    flipped = historical_predictions(train, val.assign(reported_next_day=1 - val["reported_next_day"]))
    assert result["probability"].tolist() == [1, 0]
    pd.testing.assert_series_equal(result["probability"], flipped["probability"])
    with pytest.raises(ValueError, match="strictly earlier"):
        historical_predictions(train.assign(date=pd.Timestamp("2021-04-01")), val)
    with pytest.raises(ValueError, match="no training history"):
        historical_predictions(train.iloc[:1], val)


def test_predictions_reject_test_rows_and_cross_model_target_mismatch():
    frame = daily_frame([0.1, 0.2], [0, 1], ["2020-04-01", "2021-04-01"])
    frame["split"] = ["train", "validation"]
    frame["pred_validation_max_f1"] = [0, 1]
    prepare_predictions(frame)
    with pytest.raises(ValueError, match="train and validation"):
        prepare_predictions(frame.replace({"validation": "test"}))
    other = frame.assign(model="other", reported_next_day=[0, 0])
    with pytest.raises(ValueError, match="different dates"):
        prepare_predictions(pd.concat([frame, other]))
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_predictions(pd.concat([frame, frame]))


def test_threshold_audit_catches_saved_labels_that_use_strict_greater_than():
    frame = daily_frame([0.001, 0.006, 0.009], [0, 1, 1])
    frame["pred_validation_max_f1"] = [0, 0, 1]
    recorded = pd.DataFrame([{
        "model": "model", "split": "validation", "threshold_rule": "validation_max_f1",
        "threshold": 0.006, "f1": 1, "selection_f1_on_validation": 1,
    }])
    row = threshold_audit(frame, recorded).iloc[0]
    brute = max(f1_score(frame["reported_next_day"], frame["probability"] >= t)
                for t in frame["probability"].unique())
    assert row["independent_max_f1"] == pytest.approx(brute)
    assert row["label_mismatches"] == 1
    assert row["recorded_threshold_mismatches"] == 1


def test_reliability_bins_include_zero_and_one():
    table = reliability_table(daily_frame([0, 0.1, 1], [0, 1, 1]))
    assert table["n_rows"].sum() == 3
    assert table["positives"].sum() == 2

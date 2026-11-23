import json

import numpy as np
import pandas as pd
import pytest

from wildfirewatch.evaluation.audit import daily_prioritization
from wildfirewatch.evaluation.priority_diagnostics import (
    HISTORY, compare_map_payload, history_group_results, longest_run,
    map_tie_key, selection_weights, swap_comparison, township_results, yearly_results,
)


def two_days():
    return pd.DataFrame({
        "model": "model", "TRM": ["000001", "000002"] * 2,
        "date": pd.to_datetime(["2021-04-01"] * 2 + ["2022-04-01"] * 2),
        "reported_next_day": [1, 0, 0, 1], "probability": [0.5, 0.5, 0.8, 0.2],
    })


def test_selection_weights_reproduce_existing_topk_metrics():
    frame = two_days()
    selected = selection_weights(frame, 1)
    expected = daily_prioritization(frame, (1,)).iloc[0]
    assert selected["weight"].sum() == expected["selections"]
    assert selected["expected_hits"].sum() == expected["expected_hits"]
    assert selected.groupby("date")["weight"].sum().eq(1).all()


def test_swap_gain_minus_loss_equals_change_in_hits():
    frame = two_days()
    historical = frame.assign(model=HISTORY, probability=[0.9, 0.1] * 2)
    selected = selection_weights(pd.concat([frame, historical]), 1)
    totals, _ = swap_comparison(selected)
    row = totals.set_index("model").loc["model"]
    assert row["lost_positives"] == pytest.approx(0.5)
    assert row["gained_positives"] == 0
    assert row["added_selection_mass"] == row["removed_selection_mass"]
    hits = selected.groupby("model")["expected_hits"].sum()
    assert row["net_positives"] == pytest.approx(hits["model"] - hits[HISTORY])


def test_swaps_reject_misaligned_historical_targets():
    frame = two_days()
    history = frame.assign(model=HISTORY, reported_next_day=0)
    with pytest.raises(ValueError, match="do not align"):
        swap_comparison(selection_weights(pd.concat([frame, history]), 1))


def test_yearly_results_use_each_years_positive_count():
    selected = selection_weights(two_days(), 1)
    results = yearly_results(selected).set_index("year")
    assert results.loc[2021, "recall"] == pytest.approx(0.5)
    assert results.loc[2022, "recall"] == 0


def test_runs_stop_at_calendar_gaps_and_inactive_days():
    dates = pd.Series(pd.to_datetime(["2021-10-30", "2021-10-31", "2022-04-01", "2022-04-02", "2022-04-03"]))
    assert longest_run(dates, pd.Series([True, True, True, False, True])) == 2
    assert longest_run(dates, pd.Series([False] * 5)) == 0


def test_fractional_selection_is_not_a_certain_alert_streak():
    frame = two_days().assign(probability=0.5, reported_next_day=0)
    train = frame.assign(date=frame["date"] - pd.DateOffset(years=2))
    result = township_results(selection_weights(frame, 1), train)
    assert result["certain_no_report_run"].eq(0).all()
    assert result["possible_no_report_run"].eq(1).all()


def test_zero_report_history_group_is_defined_from_train_only():
    frame = two_days()
    train = frame.iloc[:2].assign(reported_next_day=[0, 1])
    results = history_group_results(selection_weights(frame, 1), train).set_index("history_group")
    assert results.loc["no_training_reports", "positives"] == 1
    assert results.loc["no_training_reports", "townships"] == 1


@pytest.mark.parametrize("day,township,expected", [(0, 0, 857305552), (0, 1, 2300179481), (427, 75, 3895111334)])
def test_map_tie_hash_matches_javascript(day, township, expected):
    assert map_tie_key(day, township) == expected


def test_map_comparison_separates_ties_from_stale_threshold_flags(tmp_path):
    frame = two_days().iloc[:2].assign(pred_validation_max_f1=[0, 1])
    payload = {
        "dates": ["2021-04-01"], "next_dates": ["2021-04-02"],
        "trms": ["000001", "000002"], "fires": [[0]], "top_k": 1,
        "models": [{"key": "model", "scores": [[0.5, 0.5]],
                    "daily_recall": 0.5, "threshold_flags": ["11"]}],
    }
    path = tmp_path / "map.html"
    path.write_text("var data = " + json.dumps(payload) + ";")
    summary, selections = compare_map_payload(path, frame)
    assert summary.iloc[0]["map_hits"] == 1
    assert summary.iloc[0]["payload_expected_recall"] == 0.5
    assert summary.iloc[0]["threshold_label_mismatches"] == 1
    assert selections["map_selected"].sum() == 1
    payload["next_dates"] = ["2021-04-03"]
    path.write_text("var data = " + json.dumps(payload) + ";")
    with pytest.raises(ValueError, match="prediction date"):
        compare_map_payload(path, frame)

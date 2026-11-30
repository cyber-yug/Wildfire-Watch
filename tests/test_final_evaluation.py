import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wildfirewatch.evaluation.final_evaluation import (
    alert_results, check_cutoff, check_lock, check_rows, check_same_features, check_same_scores, list_years,
    max_f1_threshold, score_summary, scored_years, threshold_rows, topk_by_year, uses_balanced_weights, write_lock,
)
from wildfirewatch.evaluation.ranking import cutoff_selection

SPLIT = {"train_end_year": 2020, "validation_end_year": 2022, "test_start_year": 2023, "test_end_year": 2025}
TARGET = "reported_next_day"
SCRIPT = Path(__file__).resolve().parents[1] / "scripts/16_final_evaluation.py"


def panel(years=(2021, 2022), townships=4):
    rows = [{"TRM": f"{t:06d}", "date": pd.Timestamp(f"{year}-06-01"), TARGET: int(t == 1), "feature": t / 10}
            for year in years for t in range(1, townships + 1)]
    return pd.DataFrame(rows)


def test_validation_dry_run_never_reaches_test_years():
    assert scored_years("validation", SPLIT) == (2021, 2022)
    assert scored_years("test", SPLIT) == (2023, 2025)
    with pytest.raises(ValueError, match="mode"):
        scored_years("train", SPLIT)


def test_test_mode_adds_an_up_to_date_historical_list():
    assert list_years(2007, 2020, (2021, 2022)) == [(2007, 2020)]
    assert list_years(2007, 2020, (2023, 2025)) == [(2007, 2020), (2007, 2022)]


def test_incomplete_or_duplicated_years_are_rejected():
    frame = panel()
    check_rows(frame, {"n_rows": 8, "n_positive": 2})
    with pytest.raises(ValueError, match="config says"):
        check_rows(frame.iloc[:-1], {"n_rows": 8, "n_positive": 2})
    with pytest.raises(ValueError, match="Duplicate"):
        check_rows(pd.concat([frame, frame.iloc[:1]]), {"n_rows": 9, "n_positive": 3})


def test_a_different_model_is_rejected_by_its_cutoff():
    scores = np.arange(1, 11) / 10
    assert check_cutoff(scores, 2, per_day=1, frozen=0.9) == pytest.approx(0.9)
    with pytest.raises(ValueError, match="agreed"):
        check_cutoff(scores + 0.01, 2, per_day=1, frozen=0.9)


def test_a_different_saved_model_is_rejected():
    check_same_scores([0.1, 0.2], [0.1, 0.2 + 1e-9])
    for other in ([0.1, 0.21], [0.1, np.nan]):
        with pytest.raises(ValueError, match="differ"):
            check_same_scores([0.1, 0.2], other)


def test_earlier_features_may_not_change_when_later_years_are_added():
    frame = panel()
    check_same_features(frame, frame.sample(frac=1, random_state=0), ["feature"])
    moved = frame.copy()
    moved.loc[0, "feature"] += 0.01
    with pytest.raises(ValueError, match="feature"):
        check_same_features(frame, moved, ["feature"])
    with pytest.raises(ValueError, match="different rows"):
        check_same_features(frame, frame.iloc[1:], ["feature"])


def test_lock_blocks_a_second_test_run_without_a_reason(tmp_path):
    lock = tmp_path / "LOCK.json"
    assert check_lock(lock, None) == []
    write_lock(lock, [], {"model": "B10"})
    for reason in (None, "   "):
        with pytest.raises(PermissionError, match="already scored"):
            check_lock(lock, reason)
    previous = check_lock(lock, "fixed a bug in the Top-K tie rule")
    write_lock(lock, previous, {"model": "B10", "rerun_reason": "fixed a bug in the Top-K tie rule"})
    runs = json.loads(lock.read_text())["runs"]
    assert len(runs) == 2
    assert runs[1]["rerun_reason"].startswith("fixed")
    assert all("utc" in run for run in runs)


def test_score_summary_corrects_brier_only_for_balanced_models():
    y, p = np.array([0, 0, 0, 1]), np.array([0.5, 0.4, 0.6, 0.9])
    assert np.isnan(score_summary("m", y, p, train_rate=0.25, balanced=False)["brier_corrected"])
    full = score_summary("m", y, p, train_rate=0.25, balanced=True)
    assert full["brier_corrected"] < full["brier"]
    assert full["brier_always_training_rate"] == pytest.approx(0.1875)


def test_balanced_weights_are_found_inside_pipelines_too():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    weighted = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(class_weight="balanced"))])
    assert uses_balanced_weights(weighted)
    assert uses_balanced_weights(RandomForestClassifier(class_weight="balanced_subsample"))
    assert not uses_balanced_weights(LogisticRegression())
    assert not uses_balanced_weights(LogisticRegression(class_weight={0: 1, 1: 10}))
    assert not uses_balanced_weights(object())


def test_confusion_matrix_uses_the_given_thresholds():
    rows = threshold_rows("m", [0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9], {"low": 0.3, "high": 0.7})
    assert [(r["rule"], r["tp"], r["fp"], r["fn"], r["tn"]) for r in rows] == [("low", 2, 1, 0, 1), ("high", 1, 0, 1, 2)]


def test_last_digit_noise_cannot_move_a_row_across_a_threshold():
    y, p = np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.8])
    threshold = max_f1_threshold(y, p)
    assert threshold == pytest.approx(0.3)
    for noise in (-1e-15, 0.0, 1e-15):
        row = threshold_rows("m", y, p + noise, {"max F1": threshold})[0]
        assert (row["tp"], row["fp"], row["fn"], row["tn"]) == (2, 0, 0, 2)


def test_alert_results_add_up_over_years():
    frame = panel()
    selected = cutoff_selection(frame, frame["feature"].map(lambda v: 1 - v), 0.8, model="m")
    table = alert_results(selected).set_index("year")
    assert set(table.index) == {"all", "2021", "2022"}
    assert table.loc["all", "alerts"] == table.loc[["2021", "2022"], "alerts"].sum() == 4
    assert table.loc["all", "hits"] == 2 and table.loc["all", "missed"] == 0
    assert table.loc["all", "alerts_per_day"] == 2


def test_alert_days_do_not_depend_on_other_days():
    frame = panel()
    scores = frame["feature"].to_numpy()
    before = cutoff_selection(frame, scores, 0.3, model="m")
    later = scores.copy()
    later[frame["date"].dt.year.eq(2022).to_numpy()] = 0.99
    after = cutoff_selection(frame, later, 0.3, model="m")
    first_year = frame["date"].dt.year.eq(2021).to_numpy()
    assert (before.loc[first_year, "weight"] == after.loc[first_year, "weight"]).all()


def test_topk_by_year_reports_overall_and_each_year():
    result = topk_by_year(panel().assign(model="m", probability=lambda f: 1 - f["feature"]), (1,))
    assert set(result["year"]) == {"all", "2021", "2022"}
    assert result.loc[result["year"].eq("all"), "recall"].iloc[0] == pytest.approx(1.0)


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("final_evaluation_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "LOCK", tmp_path / "LOCK.json")

    def no_data(*_):
        raise AssertionError("Data was loaded before the guard")

    monkeypatch.setattr(module, "load_panel", no_data)
    monkeypatch.setattr(module, "load_experiments", no_data)
    return module


def test_test_mode_needs_confirmation_before_any_data_is_loaded(script, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["16", "--mode", "test"])
    with pytest.raises(SystemExit, match="confirm-final-test"):
        script.main()
    assert not script.LOCK.exists()


def test_second_test_run_stops_before_any_data_is_loaded(script, monkeypatch):
    write_lock(script.LOCK, [], {"model": "B10"})
    monkeypatch.setattr(sys, "argv", ["16", "--mode", "test", "--confirm-final-test"])
    with pytest.raises(PermissionError, match="already scored"):
        script.main()


@pytest.mark.parametrize("status", [" M scripts/16_final_evaluation.py", "?? scripts/16_final_evaluation.py"])
def test_test_mode_needs_committed_code(script, monkeypatch, status):
    calls = []

    def fake_git(*args):
        calls.append(args)
        return "abc123" if args[0] == "rev-parse" else status

    monkeypatch.setattr(script, "git", fake_git)
    monkeypatch.setattr(sys, "argv", ["16", "--mode", "test", "--confirm-final-test"])
    with pytest.raises(SystemExit, match="Commit or remove"):
        script.main()
    assert not script.LOCK.exists()
    # New, never-committed files must be listed too.
    assert not any(str(arg).startswith("--untracked-files") for arg in calls[-1])


def test_test_mode_needs_a_git_repository(script, monkeypatch):
    monkeypatch.setattr(script, "git", lambda *_: "")
    monkeypatch.setattr(sys, "argv", ["16", "--mode", "test", "--confirm-final-test"])
    with pytest.raises(SystemExit, match="git repository"):
        script.main()
    assert not script.LOCK.exists()

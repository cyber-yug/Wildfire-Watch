from __future__ import annotations

import math

import pandas as pd
import pytest

from wildfirewatch.evaluation.township_ranking import (
    daily_recall_at_top_k,
    load_validation_predictions,
    prioritization_metrics,
    recall_at_top_k,
    township_risk_summary,
)

TOWNSHIPS = ["068104", "069104", "070104"]
RANDOM_FOREST_SCORES = {"068104": 0.8, "069104": 0.5, "070104": 0.1}
VALIDATION_FIRE_DAYS = {"068104": 2, "069104": 1, "070104": 0}


def toy_predictions() -> pd.DataFrame:
    rows = []
    validation_dates = pd.date_range("2021-06-01", periods=4, freq="D")
    train_dates = pd.date_range("2019-06-01", periods=4, freq="D")
    for model in ("random_forest", "baseline"):
        for trm in TOWNSHIPS:
            for index, date in enumerate(validation_dates):
                score = RANDOM_FOREST_SCORES[trm] if model == "random_forest" else 0.01
                fire = int(index < VALIDATION_FIRE_DAYS[trm])
                rows.append(
                    {
                        "TRM": trm,
                        "date": date,
                        "reported_next_day": fire,
                        "model": model,
                        "split": "validation",
                        "probability": score,
                        "pred_fixed_0.50": int(score >= 0.5),
                        "pred_validation_max_f1": int(score >= 0.4),
                    }
                )
            # Train rows carry fires everywhere; they must not reach the summary.
            for date in train_dates:
                rows.append(
                    {
                        "TRM": trm,
                        "date": date,
                        "reported_next_day": 1,
                        "model": model,
                        "split": "train",
                        "probability": 0.99,
                        "pred_fixed_0.50": 1,
                        "pred_validation_max_f1": 1,
                    }
                )
    return pd.DataFrame(rows)


def test_summary_uses_validation_rows_only():
    summary = township_risk_summary(toy_predictions())
    forest = summary[summary["model"] == "random_forest"].set_index("TRM")
    assert forest["n_days"].tolist() == [4, 4, 4]
    assert forest["observed_fire_days"].to_dict() == VALIDATION_FIRE_DAYS
    assert forest.loc["068104", "mean_score"] == pytest.approx(0.8)
    assert forest.loc["069104", "observed_rate"] == pytest.approx(0.25)
    assert forest["predicted_positive_days"].to_dict() == {"068104": 4, "069104": 4, "070104": 0}


def test_test_rows_are_rejected():
    predictions = toy_predictions()
    test_rows = predictions.head(2).assign(split="test", date=pd.Timestamp("2023-06-01"))
    with pytest.raises(ValueError, match="reserved"):
        township_risk_summary(pd.concat([predictions, test_rows], ignore_index=True))


def test_rank_one_is_highest_mean_score():
    summary = township_risk_summary(toy_predictions())
    forest = summary[summary["model"] == "random_forest"].set_index("TRM")
    assert forest["risk_rank"].to_dict() == {"068104": 1, "069104": 2, "070104": 3}
    assert forest.loc["068104", "risk_percentile"] == pytest.approx(1.0)
    assert forest.loc["070104", "risk_percentile"] == pytest.approx(1 / 3)
    assert forest["observed_rank"].to_dict() == {"068104": 1, "069104": 2, "070104": 3}


def test_constant_scores_share_rank():
    summary = township_risk_summary(toy_predictions())
    baseline = summary[summary["model"] == "baseline"]
    assert baseline["risk_rank"].tolist() == [1, 1, 1]


def test_duplicate_rows_are_rejected():
    predictions = toy_predictions()
    duplicated = pd.concat([predictions, predictions.head(1)], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        township_risk_summary(duplicated)


def test_study_area_filter_drops_outside_townships():
    summary = township_risk_summary(toy_predictions(), study_trms=["68104", "069104"])
    assert set(summary["TRM"]) == {"068104", "069104"}


def test_recall_at_top_k_matches_hand_count():
    scores = pd.Series([0.8, 0.5, 0.1])
    fire_days = pd.Series([2, 1, 0])
    assert recall_at_top_k(scores, fire_days, 1) == pytest.approx(2 / 3)
    assert recall_at_top_k(scores, fire_days, 2) == pytest.approx(1.0)
    assert recall_at_top_k(scores, fire_days, 10) == pytest.approx(1.0)


def test_recall_at_top_k_splits_ties_evenly():
    scores = pd.Series([0.3, 0.3, 0.3])
    fire_days = pd.Series([3, 0, 0])
    assert recall_at_top_k(scores, fire_days, 1) == pytest.approx(1 / 3)


def test_prioritization_metrics_against_random_expectation():
    metrics = prioritization_metrics(township_risk_summary(toy_predictions()), k_values=(1, 2))
    by_key = metrics.set_index(["model", "k"])
    assert by_key.loc[("random_forest", 1), "recall_at_k"] == pytest.approx(2 / 3)
    assert by_key.loc[("random_forest", 1), "random_recall_at_k"] == pytest.approx(1 / 3)
    assert by_key.loc[("random_forest", 1), "lift_over_random"] == pytest.approx(2.0)
    assert by_key.loc[("random_forest", 1), "spearman_rank_correlation"] == pytest.approx(1.0)
    assert by_key.loc[("baseline", 1), "recall_at_k"] == pytest.approx(1 / 3)
    assert math.isnan(by_key.loc[("baseline", 1), "spearman_rank_correlation"])
    assert by_key.loc[("baseline", 2), "total_fire_days"] == 3


def test_daily_recall_ranks_within_each_day():
    # Day 1: fires in 068104 and 069104; day 2: fire in 068104. Random forest ranks
    # 068104 first every day, so its top 1 holds 2 of the 3 fire township-days.
    metrics = daily_recall_at_top_k(toy_predictions(), k_values=(1, 2)).set_index(["model", "k"])
    assert metrics.loc[("random_forest", 1), "daily_recall_at_k"] == pytest.approx(2 / 3)
    assert metrics.loc[("random_forest", 2), "daily_recall_at_k"] == pytest.approx(1.0)
    assert metrics.loc[("random_forest", 1), "fire_township_days"] == 3
    assert metrics.loc[("random_forest", 1), "townships_per_day"] == 3
    # Constant scores give exactly the random expectation.
    assert metrics.loc[("baseline", 1), "daily_recall_at_k"] == pytest.approx(1 / 3)
    assert metrics.loc[("baseline", 1), "random_recall_at_k"] == pytest.approx(1 / 3)


def test_daily_recall_rejects_test_rows():
    predictions = toy_predictions()
    test_rows = predictions.head(1).assign(split="test", date=pd.Timestamp("2024-06-01"))
    with pytest.raises(ValueError, match="reserved"):
        daily_recall_at_top_k(pd.concat([predictions, test_rows], ignore_index=True))


def test_loader_restores_leading_zeros(tmp_path):
    path = tmp_path / "validation_predictions.csv"
    frame = toy_predictions()
    frame["TRM"] = frame["TRM"].astype(int)
    frame.to_csv(path, index=False)
    loaded = load_validation_predictions(path)
    assert set(loaded["TRM"]) == set(TOWNSHIPS)
    assert pd.api.types.is_datetime64_any_dtype(loaded["date"])

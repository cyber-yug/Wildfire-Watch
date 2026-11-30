import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from wildfirewatch.evaluation.interpretation import (
    feature_groups, is_alert, logistic_coefficients_by_group, shuffle_groups, summarise_swaps, swap_groups,
    tree_first_split,
)
from wildfirewatch.features.engineered_features import DRYNESS_FEATURES, HISTORY_FEATURES, NEIGHBOUR_FEATURES

GROUPS = {"temperature": ["tmax", "tmax_lag1"], "precipitation": ["prcp"]}


def synthetic(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"tmax": rng.normal(size=n), "prcp": rng.normal(size=n)})
    # tmax_lag1 is a near copy of tmax, like our lag features.
    X.insert(1, "tmax_lag1", X["tmax"] + rng.normal(scale=0.1, size=n))
    y = (X["tmax"] + rng.normal(scale=0.5, size=n) > 1).astype(int)
    return X, y


def test_original_weather_features_get_weather_groups():
    groups = feature_groups(["tmax", "tmax_lag1", "tmin_roll14", "prcp_roll7_sum", "vp", "swe_roll3", "srad_lag7", "doy"])
    assert groups["temperature"] == ["tmax", "tmax_lag1", "tmin_roll14"]
    assert groups["precipitation"] == ["prcp_roll7_sum"]
    assert groups["calendar"] == ["doy"]


def test_b10_features_get_their_own_groups():
    features = ["month", "doy", "sin_doy", "cos_doy", *DRYNESS_FEATURES, *HISTORY_FEATURES, *NEIGHBOUR_FEATURES]
    groups = feature_groups(features)
    assert list(groups) == ["calendar", "dryness", "township history", "nearby fires"]
    # prcp_sum30 and tmax_anom30 are dryness features, not the original weather ones.
    assert "prcp_sum30" in groups["dryness"] and "tmax_anom30" in groups["dryness"]
    assert sum(len(columns) for columns in groups.values()) == 22


def test_unknown_feature_is_rejected():
    with pytest.raises(ValueError, match="known group"):
        feature_groups(["tmax", "wind_speed"])


def test_alert_rule_includes_the_cutoff_itself():
    assert is_alert([0.1, 0.2, 0.3], 0.2).tolist() == [False, True, True]


def test_shuffling_the_used_group_hurts_and_the_unused_group_does_not():
    X, y = synthetic()
    model = LogisticRegression().fit(X, y)
    table = shuffle_groups(model, X, y, GROUPS, cutoff=0.5, n_repeats=5).set_index("group")
    assert list(table.index) == ["not shuffled", "temperature", "precipitation"]
    assert table.loc["not shuffled", "roc_auc"] - table.loc["temperature", "roc_auc"] > 0.2
    assert abs(table.loc["not shuffled", "roc_auc"] - table.loc["precipitation", "roc_auc"]) < 0.02
    assert table.loc["temperature", "hits"] < table.loc["not shuffled", "hits"]


def test_shuffling_is_repeatable_with_a_seed():
    X, y = synthetic()
    model = LogisticRegression().fit(X, y)
    first = shuffle_groups(model, X, y, GROUPS, n_repeats=3, seed=1)
    again = shuffle_groups(model, X, y, GROUPS, n_repeats=3, seed=1)
    pd.testing.assert_frame_equal(first, again)
    assert "alerts" not in first.columns


def test_swapping_shows_which_group_pushed_a_score_up():
    X, y = synthetic()
    model = LogisticRegression().fit(X, y)
    hot = X[X["tmax"] > 1.5]
    swapped = swap_groups(model, hot, X, GROUPS, n_reference=50)
    assert len(swapped) == len(hot)
    assert (swapped["score"] - swapped["typical temperature"]).mean() > 0.3
    assert (swapped["score"] - swapped["typical precipitation"]).abs().mean() < 0.05


def test_swap_summary_counts_alerts_that_depend_on_a_group():
    swapped = pd.DataFrame({"score": [0.9, 0.8, 0.7, 0.6],
                            "typical temperature": [0.1, 0.2, 0.9, 0.9],
                            "typical precipitation": [0.9, 0.8, 0.7, 0.6]})
    table = summarise_swaps(swapped, GROUPS, cutoff=0.5).set_index("group")
    assert table.loc["temperature", "share_decided"] == 0.5
    assert table.loc["precipitation", "share_decided"] == 0
    assert table.loc["temperature", "mean_change"] == pytest.approx(0.225)


def test_logistic_coefficients_are_summed_by_group():
    X, y = synthetic()
    pipeline = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression())]).fit(X, y)
    table = logistic_coefficients_by_group(pipeline, list(X.columns), GROUPS)
    assert table.iloc[0]["group"] == "temperature"
    assert table.iloc[0]["n_features"] == 2
    assert table.iloc[0]["sum_of_sizes"] >= abs(table.iloc[0]["plain_sum"])


def test_tree_first_split_is_the_informative_feature():
    X, y = synthetic()
    tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X[["tmax", "prcp"]], y)
    split = tree_first_split(tree, ["tmax", "prcp"])
    assert split["feature"] == "tmax"
    assert 0 < split["threshold"] < 2

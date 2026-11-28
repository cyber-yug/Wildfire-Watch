"""Leakage and correctness checks for engineered features and ranking metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wildfirewatch.evaluation.audit import daily_prioritization
from wildfirewatch.evaluation.ranking import daily_topk, selection_probability
from wildfirewatch.features.engineered_features import (
    DRYNESS_FEATURES,
    HISTORY_FEATURES,
    NEIGHBOUR_FEATURES,
    dryness_features,
    history_features,
    neighbour_features,
)

TRMS = ["028085", "029085"]
CENTS = pd.DataFrame({"TRM": TRMS, "latitude": [51.40, 51.49], "longitude": [-115.04, -115.04]})


def _weather(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2006-01-01", "2008-12-31", freq="D")
    rows = []
    for trm in TRMS:
        n = len(dates)
        rows.append(pd.DataFrame({
            "TRM": trm, "date": dates,
            "tmax": rng.normal(10, 8, n), "prcp": rng.exponential(2, n) * (rng.random(n) < 0.4),
            "vp": rng.uniform(200, 1200, n), "swe": np.clip(rng.normal(10, 20, n), 0, None),
        }))
    return pd.concat(rows, ignore_index=True)


def _fires() -> pd.DataFrame:
    return pd.DataFrame({
        "TRM": ["028085", "028085", "029085", "028085", "029085"],
        "reported_datetime": ["2006-05-03 14:00", "2007-06-10 09:00", "2007-06-11 10:00",
                              "2008-05-20 12:00", "2008-07-01 08:00"],
        "latitude": [51.40, 51.40, 51.49, 51.40, 51.49],
        "longitude": [-115.04, -115.04, -115.04, -115.04, -115.04],
    })


CUTOFF = pd.Timestamp("2008-05-19")


def test_history_and_neighbour_ignore_reports_after_t():
    weather = _weather()
    fires = _fires()
    later = fires.copy()
    # Add many reports after the cutoff, including on t+1.
    extra = pd.DataFrame({
        "TRM": ["028085"] * 3 + ["029085"] * 3,
        "reported_datetime": ["2008-05-20 01:00", "2008-05-25", "2008-08-01"] * 2,
        "latitude": [51.40] * 3 + [51.49] * 3, "longitude": [-115.04] * 6,
    })
    later = pd.concat([later, extra], ignore_index=True)
    for build in (lambda f: history_features(weather, f), lambda f: neighbour_features(weather, f, CENTS)):
        a, b = build(fires), build(later)
        keep = a["date"] <= CUTOFF
        pd.testing.assert_frame_equal(a[keep].reset_index(drop=True), b[keep].reset_index(drop=True))


def test_dryness_ignores_weather_after_t():
    weather = _weather()
    changed = weather.copy()
    future = changed["date"] > CUTOFF
    changed.loc[future, ["tmax", "prcp", "vp", "swe"]] = 999.0
    a, b = dryness_features(weather), dryness_features(changed)
    keep = a["date"] <= CUTOFF
    pd.testing.assert_frame_equal(a[keep].reset_index(drop=True), b[keep].reset_index(drop=True))


def test_report_on_t_counts_but_t_plus_one_does_not():
    weather = _weather()
    feats = history_features(weather, _fires()).set_index(["TRM", "date"])
    on_day = feats.loc[("028085", pd.Timestamp("2008-05-20")), "hist_log_reports_7d"]
    day_before = feats.loc[("028085", pd.Timestamp("2008-05-19")), "hist_log_reports_7d"]
    assert on_day == pytest.approx(np.log1p(1))
    assert day_before == pytest.approx(0.0)
    assert feats.loc[("028085", pd.Timestamp("2008-05-20")), "hist_log_days_since_report"] == pytest.approx(0.0)


def test_prior_year_rate_uses_earlier_years_only():
    weather = _weather()
    feats = history_features(weather, _fires())
    feats["year"] = feats["date"].dt.year
    per_year = feats.groupby(["TRM", "year"])["hist_log_rate_prior_years"].nunique(dropna=False)
    assert (per_year == 1).all()
    assert feats.loc[feats["year"] == 2006, "hist_log_rate_prior_years"].isna().all()
    rates = feats.groupby(["TRM", "year"])["hist_log_rate_prior_years"].first()
    # 028085 had a 2006 report, 029085 did not: 028085 must rank higher in 2007.
    assert rates[("028085", 2007)] > rates[("029085", 2007)]
    # The 2007 rate must not see 2007 reports: 029085's first report is in 2007.
    no_2007 = _fires().iloc[[0, 3, 4]]
    alt = history_features(weather, no_2007)
    alt_rate = alt.loc[(alt["TRM"] == "029085") & (alt["date"].dt.year == 2007), "hist_log_rate_prior_years"].iloc[0]
    assert alt_rate == pytest.approx(rates[("029085", 2007)])


def test_neighbour_excludes_own_township():
    weather = _weather()
    feats = neighbour_features(weather, _fires(), CENTS).set_index(["TRM", "date"])
    day = pd.Timestamp("2007-06-10")
    assert feats.loc[("028085", day), "nbr_log_fires_7d"] == pytest.approx(0.0)
    assert feats.loc[("029085", day), "nbr_log_fires_7d"] == pytest.approx(np.log1p(1))
    assert feats.loc[("028085", day), "reg_log_fires_1d"] == pytest.approx(np.log1p(1))


def test_dryness_values():
    weather = _weather()
    feats = dryness_features(weather)
    assert set(DRYNESS_FEATURES) <= set(feats.columns)
    assert (feats["vpd_kpa"] >= 0).all() and (feats["dry_run_days"] >= 0).all()
    one = weather[weather["TRM"] == "028085"].reset_index(drop=True)
    f1 = feats[feats["TRM"] == "028085"].reset_index(drop=True)
    i = 100
    assert f1.loc[i, "prcp_sum30"] == pytest.approx(one.loc[i - 29:i, "prcp"].sum())
    run = 0
    for value in one.loc[:i, "prcp"]:
        run = run + 1 if value < 1.0 else 0
    assert f1.loc[i, "dry_run_days"] == run


def test_rejects_gappy_calendar():
    weather = _weather().drop(index=10)
    with pytest.raises(ValueError):
        dryness_features(weather)


def test_feature_names_are_unique():
    names = DRYNESS_FEATURES + HISTORY_FEATURES + NEIGHBOUR_FEATURES
    assert len(names) == len(set(names))


def _ranking_frame(seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-05-01", periods=30)
    rows = []
    for d in dates:
        scores = rng.choice([0.1, 0.2, 0.3, 0.5], size=12)  # many ties
        y = (rng.random(12) < 0.15).astype(int)
        rows.append(pd.DataFrame({"TRM": [f"{i:06d}" for i in range(12)], "date": d,
                                  "probability": scores, "reported_next_day": y}))
    return pd.concat(rows, ignore_index=True)


@pytest.mark.parametrize("k", [1, 3, 5, 12, 20])
def test_daily_topk_matches_audit_implementation(k):
    frame = _ranking_frame()
    ours = daily_topk(frame, "probability", (k,))
    theirs = daily_prioritization(frame.assign(model="m"), (k,)).iloc[0]
    assert ours[f"recall_at_{k}"] == pytest.approx(theirs["recall"])
    assert ours[f"precision_at_{k}"] == pytest.approx(theirs["precision"])
    assert ours[f"random_recall_at_{k}"] == pytest.approx(theirs["random_recall"])


def test_selection_probability_sums_to_k():
    frame = _ranking_frame()
    prob = selection_probability(frame, "probability", 5)
    assert prob.groupby(frame["date"]).sum().round(9).eq(5).all()


def _budget_frame(n_townships=5, n_days=4, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-06-01", periods=n_days)
    frame = pd.DataFrame([(f"{i:06d}", d) for d in dates for i in range(n_townships)], columns=["TRM", "date"])
    frame["reported_next_day"] = rng.integers(0, 2, len(frame))
    frame["score"] = rng.uniform(0, 1, len(frame))
    return frame


def test_budget_cutoff_matches_period_top_k_on_the_same_rows():
    from wildfirewatch.evaluation.alert_budget import budget_selection
    from wildfirewatch.evaluation.ranking import budget_cutoff, cutoff_selection

    frame = _budget_frame()
    cutoff = budget_cutoff(frame["score"], 7)
    fixed = cutoff_selection(frame, frame["score"], cutoff, model="m")
    topk = budget_selection(frame, frame["score"], 7, model="m")
    assert fixed["weight"].sum() == 7
    assert np.allclose(fixed["weight"], topk["weight"])


def test_fixed_cutoff_lets_the_alert_count_change_on_new_rows():
    from wildfirewatch.evaluation.ranking import budget_cutoff, cutoff_selection

    frame = _budget_frame()
    cutoff = budget_cutoff(frame["score"], 6)
    hotter = cutoff_selection(frame, frame["score"] + 0.2, cutoff, model="m")
    assert hotter["weight"].sum() > 6
    assert set(hotter["weight"].unique()) <= {0.0, 1.0}
    assert np.allclose(hotter["expected_hits"], hotter["weight"] * frame["reported_next_day"])


def test_budget_cutoff_rejects_bad_totals():
    from wildfirewatch.evaluation.ranking import budget_cutoff

    with pytest.raises(ValueError):
        budget_cutoff([0.1, 0.2], 3)
    with pytest.raises(ValueError):
        budget_cutoff([0.1, np.nan], 1)

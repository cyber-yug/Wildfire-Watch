import numpy as np
import pandas as pd
import pytest

from wildfirewatch.evaluation.alert_budget import (
    alerts_per_day, budget_curve, budget_scores, budget_selection, choose_beta, day_risk,
)
from wildfirewatch.evaluation.audit import daily_prioritization, historical_predictions

TARGET = "reported_next_day"


def panel(n_townships=6, n_days=4, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-06-01", periods=n_days)
    frame = pd.DataFrame(
        [(f"{i:06d}", d) for d in dates for i in range(1, n_townships + 1)], columns=["TRM", "date"]
    )
    frame[TARGET] = rng.integers(0, 2, len(frame))
    frame["probability"] = rng.uniform(0.01, 0.99, len(frame))
    return frame


def rates_for(frame):
    return pd.Series(np.linspace(0.06, 0.01, frame["TRM"].nunique()), index=sorted(frame["TRM"].unique()))


def test_day_risk_is_the_daily_mean_and_ignores_labels():
    frame = panel()
    risk = day_risk(frame, frame["probability"])
    assert np.allclose(risk.to_numpy(), frame.groupby("date")["probability"].mean().to_numpy())
    flipped = frame.assign(**{TARGET: 1 - frame[TARGET]})
    assert day_risk(flipped, flipped["probability"]).equals(risk)


def test_beta_zero_matches_the_fixed_daily_list():
    frame = panel()
    rates = rates_for(frame)
    risk = day_risk(frame, frame["probability"])
    k = 2
    selected = budget_selection(frame, budget_scores(frame, rates, risk, 0.0), k * frame["date"].nunique(), model="b")
    fixed = daily_prioritization(frame.assign(model="h", probability=frame["TRM"].map(rates)), (k,)).iloc[0]
    assert selected["expected_hits"].sum() == pytest.approx(fixed["expected_hits"])
    assert selected.groupby("date")["weight"].sum().eq(k).all()


def test_selection_uses_exactly_the_budget_and_shares_ties():
    frame = panel(n_townships=4, n_days=1)
    selected = budget_selection(frame, np.array([3.0, 1.0, 1.0, 0.0]), 2, model="b")
    assert selected["weight"].sum() == pytest.approx(2)
    assert selected["weight"].tolist() == [1.0, 0.5, 0.5, 0.0]


def test_larger_beta_moves_alerts_to_riskier_days():
    frame = panel(n_townships=5, n_days=2)
    # Day 2 looks much riskier than day 1.
    frame["probability"] = np.where(frame["date"].eq(frame["date"].max()), 0.9, 0.01)
    rates = rates_for(frame)
    risk = day_risk(frame, frame["probability"])
    selected = budget_selection(frame, budget_scores(frame, rates, risk, 5.0), 4, model="b")
    per_day = selected.groupby("date")["weight"].sum()
    assert per_day.iloc[1] == pytest.approx(4)
    assert per_day.iloc[0] == pytest.approx(0)
    spread = alerts_per_day(selected).iloc[0]
    assert spread["days_with_no_alerts"] == 1
    assert spread["max_alerts_per_day"] == pytest.approx(4)


def test_negative_beta_and_unknown_township_are_rejected():
    frame = panel()
    risk = day_risk(frame, frame["probability"])
    with pytest.raises(ValueError, match="zero or positive"):
        budget_scores(frame, rates_for(frame), risk, -1.0)
    with pytest.raises(ValueError, match="no training rate"):
        budget_scores(frame, rates_for(frame).iloc[:-1], risk, 1.0)


def test_budget_must_fit_the_rows():
    frame = panel(n_townships=2, n_days=1)
    with pytest.raises(ValueError, match="positive integer"):
        budget_selection(frame, np.zeros(2), 3, model="b")


def test_choice_prefers_the_fixed_list_on_ties():
    curve = pd.DataFrame({
        "risk_source": "m", "beta": [0.0, 1.0, 2.0], "alerts_per_day": 10,
        "expected_hits": [5.0, 5.0, 4.0], "positives": 10, "recall": [0.5, 0.5, 0.4],
    })
    assert choose_beta(curve).iloc[0]["beta"] == 0


def test_curve_covers_each_beta_and_budget():
    frame = panel()
    rates = rates_for(frame)
    curve = budget_curve(frame, rates, day_risk(frame, frame["probability"]), risk_source="m",
                         betas=(0.0, 1.0), per_day=(1, 2))
    assert len(curve) == 4
    assert curve.loc[curve["beta"].eq(0) & curve["alerts_per_day"].eq(2), "total_alerts"].iloc[0] == 8


def test_beta_zero_matches_audit_historical_ranking():
    # Training rows with distinct township rates (5, 4, 3, 2, 1, 0 reports in 10 days).
    days = pd.date_range("2019-06-01", periods=10)
    train = pd.DataFrame(
        [(f"{i:06d}", d, int(j < 6 - i)) for i in range(1, 7) for j, d in enumerate(days)],
        columns=["TRM", "date", TARGET],
    )
    val = panel(seed=1)
    raw = train.groupby("TRM")[TARGET].mean()
    history = historical_predictions(train, val.drop(columns="probability"))
    selected = budget_selection(val, budget_scores(val, raw, day_risk(val, val["probability"]), 0.0),
                                2 * val["date"].nunique(), model="b")
    expected = daily_prioritization(history, (2,)).iloc[0]["expected_hits"]
    assert selected["expected_hits"].sum() == pytest.approx(expected)

import numpy as np
import pandas as pd
import pytest

from wildfirewatch.evaluation.audit import daily_prioritization, historical_predictions
from wildfirewatch.evaluation.hybrid_ranking import (
    choose_weather_weight, hybrid_scores, inner_selection_data, paired_day_bootstrap,
    run_summary, smoothed_township_rates, swap_breakdown, weight_curve, within_day_weather_signal,
)

TARGET = "reported_next_day"


def panel(n_townships=6, dates=("2021-06-01", "2021-06-02", "2021-06-03"), seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        [(f"{i:06d}", pd.Timestamp(d)) for d in dates for i in range(1, n_townships + 1)],
        columns=["TRM", "date"],
    )
    frame[TARGET] = rng.integers(0, 2, len(frame))
    frame["probability"] = rng.uniform(0.01, 0.99, len(frame))
    return frame


def history_panel():
    """Training rows with distinct township rates, including one township with no reports."""
    dates = pd.date_range("2018-06-01", periods=10)
    rows = []
    for i, positives in enumerate([5, 3, 2, 1, 1, 0], start=1):
        for j, day in enumerate(dates):
            rows.append((f"{i:06d}", day, int(j < positives)))
    return pd.DataFrame(rows, columns=["TRM", "date", TARGET])


def test_rates_keep_raw_order_and_stay_positive():
    train = history_panel()
    rates = smoothed_township_rates(train)
    raw = train.groupby("TRM")[TARGET].mean()
    assert (rates > 0).all()
    assert rates.rank().equals(raw.rank())


def test_weight_zero_matches_historical_ranking():
    train, val = history_panel(), panel()
    rates = smoothed_township_rates(train)
    signal = within_day_weather_signal(val, val["probability"])
    hybrid = val.assign(model="hybrid", probability=hybrid_scores(val, rates, signal, 0.0))
    history = historical_predictions(train, val.drop(columns="probability"))
    for k in (1, 2, 4):
        got = daily_prioritization(hybrid, (k,)).iloc[0]
        expected = daily_prioritization(history, (k,)).iloc[0]
        assert got["expected_hits"] == pytest.approx(expected["expected_hits"])


def test_large_weight_follows_weather_model_order():
    train, val = history_panel(), panel()
    rates = smoothed_township_rates(train)
    signal = within_day_weather_signal(val, val["probability"])
    hybrid = val.assign(model="hybrid", probability=hybrid_scores(val, rates, signal, 1e4))
    model = val.assign(model="model")
    for k in (1, 3):
        assert daily_prioritization(hybrid, (k,)).iloc[0]["expected_hits"] == pytest.approx(
            daily_prioritization(model, (k,)).iloc[0]["expected_hits"]
        )


def test_signal_ignores_labels_and_shifts_shared_by_a_date():
    val = panel()
    signal = within_day_weather_signal(val, val["probability"])
    flipped = val.assign(**{TARGET: 1 - val[TARGET]})
    assert within_day_weather_signal(flipped, flipped["probability"]).equals(signal)
    logit = np.log(val["probability"] / (1 - val["probability"]))
    shift = val["date"].map({d: s for d, s in zip(sorted(val["date"].unique()), [-2.0, 0.5, 3.0])})
    shifted = 1 / (1 + np.exp(-(logit + shift)))
    assert np.allclose(within_day_weather_signal(val, shifted), signal)
    assert np.allclose(signal.groupby(val["date"]).mean(), 0)


def test_large_weights_do_not_create_false_ties():
    # A logistic transform would round these to 0 or 1 and tie them at the Top-K cutoff.
    val = panel(n_townships=20, dates=("2021-06-01",))
    rates = pd.Series(1e-4, index=val["TRM"].unique())
    scores = hybrid_scores(val, rates, np.linspace(-40, 40, 20), 10.0)
    assert pd.Series(scores).round(12).nunique() == 20
    assert scores.min() == 0 and scores.max() == 1


def test_negative_weight_is_rejected():
    val = panel()
    with pytest.raises(ValueError, match="zero or positive"):
        hybrid_scores(val, smoothed_township_rates(history_panel()), np.zeros(len(val)), -0.1)


def test_unknown_township_is_rejected():
    val = panel(n_townships=7)
    with pytest.raises(ValueError, match="no training rate"):
        hybrid_scores(val, smoothed_township_rates(history_panel()), np.zeros(len(val)), 0.0)


def test_choice_prefers_history_when_weights_tie():
    curve = pd.DataFrame({
        "weather_model": "m", "k": 10, "weather_weight": [0.0, 0.5, 1.0],
        "expected_hits": [5.0, 5.0, 4.0], "positives": 10, "recall": [0.5, 0.5, 0.4],
    })
    chosen = choose_weather_weight(curve).iloc[0]
    assert chosen["weather_weight"] == 0
    assert chosen["selection_gain_hits"] == 0


def test_choice_requires_the_historical_point():
    curve = pd.DataFrame({
        "weather_model": "m", "k": 10, "weather_weight": [0.5], "expected_hits": [5.0],
        "positives": 10, "recall": [0.5],
    })
    with pytest.raises(ValueError, match="weight 0"):
        choose_weather_weight(curve)


def test_curve_has_one_row_per_weight_and_k():
    train, val = history_panel(), panel()
    rates = smoothed_township_rates(train)
    curve = weight_curve(val, rates, within_day_weather_signal(val, val["probability"]),
                         weather_model="m", weights=(0.0, 1.0), k_values=(1, 2))
    assert len(curve) == 4
    assert set(curve["weather_weight"]) == {0.0, 1.0}


class RecordingModel:
    seen_index = None

    def fit(self, X, y):
        RecordingModel.seen_index = X.index
        return self

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 0.6), np.full(len(X), 0.4)])


def yearly_rows():
    frame = pd.DataFrame({
        "TRM": "000001",
        "date": pd.to_datetime([f"{y}-06-01" for y in range(2015, 2021)]),
        TARGET: [0, 1, 0, 1, 0, 1], "x": range(6),
    })
    return frame


def test_inner_selection_fits_only_early_years():
    frame = yearly_rows()
    fit, select, scores = inner_selection_data(
        frame, ["x"], {"m": RecordingModel}, fit_end_year=2017, selection_end_year=2020, train_end_year=2020,
    )
    years = frame.loc[RecordingModel.seen_index, "date"].dt.year
    assert years.max() == 2017
    assert select["date"].dt.year.min() == 2018
    assert len(scores["m"]) == len(select)


def test_inner_selection_cannot_reach_past_training_years():
    with pytest.raises(ValueError, match="selection_end_year <= train_end_year"):
        inner_selection_data(yearly_rows(), ["x"], {"m": RecordingModel},
                             fit_end_year=2017, selection_end_year=2021, train_end_year=2020)


def selected_pair(other_hits):
    """Two rankings over three dates; the history ranking hits once per date."""
    dates = pd.to_datetime(["2021-06-01", "2021-06-02", "2021-06-03"])
    from wildfirewatch.evaluation.priority_diagnostics import HISTORY
    return pd.DataFrame({
        "model": [HISTORY] * 3 + ["other"] * 3, "date": list(dates) * 2,
        "expected_hits": [1.0, 1.0, 1.0, *other_hits],
    })


def test_bootstrap_is_zero_for_identical_rankings():
    result = paired_day_bootstrap(selected_pair([1.0, 1.0, 1.0]), n_resamples=200).iloc[0]
    assert result["net_hits"] == 0
    assert result["ci_low"] == result["ci_high"] == 0
    assert result["days_with_different_hits"] == 0


def test_bootstrap_interval_contains_net_and_is_repeatable():
    frame = selected_pair([0.0, 1.0, 3.0])
    first = paired_day_bootstrap(frame, n_resamples=500, seed=1).iloc[0]
    second = paired_day_bootstrap(frame, n_resamples=500, seed=1).iloc[0]
    assert first["net_hits"] == pytest.approx(1.0)
    assert first["ci_low"] <= first["net_hits"] <= first["ci_high"]
    assert first.equals(second)


def test_bootstrap_requires_reference():
    frame = selected_pair([1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="missing"):
        paired_day_bootstrap(frame.loc[frame["model"].eq("other")])


def test_swap_breakdown_totals_match_swap_comparison():
    from wildfirewatch.evaluation.priority_diagnostics import selection_weights, swap_comparison

    train, val = history_panel(), panel()
    rates = smoothed_township_rates(train)
    signal = within_day_weather_signal(val, val["probability"])
    history = historical_predictions(train, val.drop(columns="probability"))
    blend = val.assign(model="blend", probability=hybrid_scores(val, rates, signal, 5.0))
    cols = ["model", "TRM", "date", TARGET, "probability"]
    selected = selection_weights(pd.concat([history[cols], blend[cols]]), k=2)
    totals, detail = swap_comparison(selected)
    parts = swap_breakdown(detail.loc[detail["model"].eq("blend")],
                           val[["TRM", "date"]].assign(weather_signal=signal.to_numpy()), rates)
    row = totals.set_index("model").loc["blend"]
    assert parts["by_month"]["gained"].sum() == pytest.approx(row["gained_positives"])
    assert parts["by_month"]["lost"].sum() == pytest.approx(row["lost_positives"])
    assert parts["by_signal"]["added"].sum() == pytest.approx(row["added_selection_mass"])
    assert parts["by_rank"]["lost"].sum() == pytest.approx(row["lost_positives"])
    assert row["added_selection_mass"] > 0  # the blend really changes the list here


def test_run_summary_counts_picked_townships_and_long_runs():
    townships = pd.DataFrame({
        "model": ["a", "a", "a", "b"], "TRM": ["1", "2", "3", "1"],
        "expected_selections": [40.0, 5.0, 0.0, 12.0],
        "certain_no_report_run": [35, 4, 0, 12],
    })
    result = run_summary(townships).set_index("model")
    assert result.loc["a", "townships_selected"] == 2
    assert result.loc["a", "townships_with_run_30_plus"] == 1
    assert result.loc["a", "median_longest_run_selected"] == pytest.approx(19.5)
    assert result.loc["b", "longest_run"] == 12

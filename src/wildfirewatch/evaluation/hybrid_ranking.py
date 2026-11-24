"""Start from historical township risk and let weather change the daily order.

The hybrid score for township ``i`` on prediction date ``t`` is

    log(historical rate_i) + weight * weather_signal_{i,t}

so a weight of 0 is the historical ranking and a large weight follows the
weather model's own within-day order. Only the order within each date matters
for daily Top-K selection, so scores are rescaled within each date.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from wildfirewatch.evaluation.audit import KEYS, TARGET, daily_prioritization
from wildfirewatch.evaluation.priority_diagnostics import HISTORY

WEATHER_MODELS = ("logistic_regression", "decision_tree", "random_forest")
DEFAULT_WEIGHTS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)
PROBABILITY_CLIP = 1e-6
SIGNAL_BANDS = ((-np.inf, 1.0, 2.0, 3.0, np.inf), ("below 1 SD", "1-2 SD", "2-3 SD", "3 SD or more"))
RANK_BANDS = ((0, 5, 8, 10, np.inf), ("1-5", "6-8", "9-10", "11 or lower"))


def smoothed_township_rates(train: pd.DataFrame) -> pd.Series:
    """Training-period report rate per township, with one pseudo-report at the overall rate.

    Each township gets ``(reports + 1) / (days + 1 / overall_rate)``. When every
    township has the same number of training days, this keeps the raw-rate
    order. Townships with no training reports stay above zero, so their log
    rate is finite.
    """
    if train.empty:
        raise ValueError("Training rows are required")
    if train.duplicated(KEYS).any():
        raise ValueError("Training rates require one row per township/date")
    overall = float(train[TARGET].mean())
    if not 0 < overall < 1:
        raise ValueError("Training rows need both report and no-report days")
    counts = train.groupby("TRM")[TARGET].agg(positives="sum", days="size")
    return (counts["positives"] + 1) / (counts["days"] + 1 / overall)


def within_day_weather_signal(frame: pd.DataFrame, probability) -> pd.Series:
    """How far a township's model log-odds sit above that date's study-area mean.

    Deviations are divided by their pooled standard deviation so one weight
    means the same thing for each model. Labels are not used, and adding the
    same amount to every township's log-odds on a date does not change the
    signal.
    """
    p = np.asarray(probability, dtype=float)
    if len(p) != len(frame):
        raise ValueError("One model score is needed per row")
    if not np.isfinite(p).all():
        raise ValueError("Model scores must be finite")
    p = np.clip(p, PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
    logit = pd.Series(np.log(p / (1 - p)), index=frame.index)
    deviation = logit - logit.groupby(frame["date"]).transform("mean")
    spread = float(deviation.std(ddof=0))
    return deviation / spread if spread > 0 else deviation * 0.0


def hybrid_scores(frame: pd.DataFrame, rates: pd.Series, signal, weight: float) -> np.ndarray:
    """Within-day ranking score in [0, 1]. It is not a probability.

    The log-scale score is rescaled from each date's minimum to its maximum.
    That keeps the order and ties within the date, and avoids the false ties a
    logistic transform would create when large weights push scores to 0 or 1.
    """
    if weight < 0:
        raise ValueError("The weather weight must be zero or positive")
    base = frame["TRM"].map(rates)
    if base.isna().any():
        raise ValueError("Township has no training rate")
    z = pd.Series(
        np.log(base.to_numpy(dtype=float)) + weight * np.asarray(signal, dtype=float),
        index=frame.index,
    )
    by_date = z.groupby(frame["date"])
    low, high = by_date.transform("min"), by_date.transform("max")
    span = high - low
    return np.where(span > 0, (z - low) / span.where(span > 0, 1.0), 0.5)


def weight_curve(
    frame: pd.DataFrame,
    rates: pd.Series,
    signal,
    *,
    weather_model: str,
    weights: Iterable[float] = DEFAULT_WEIGHTS,
    k_values=(5, 10, 20),
) -> pd.DataFrame:
    """Daily Precision/Recall@K for each weather weight."""
    rows = []
    for weight in weights:
        scored = frame[[*KEYS, TARGET]].assign(
            model=weather_model, probability=hybrid_scores(frame, rates, signal, weight)
        )
        result = daily_prioritization(scored, k_values).drop(columns="model")
        rows.append(result.assign(weather_model=weather_model, weather_weight=float(weight)))
    columns = ["weather_model", "weather_weight", "k", "expected_hits", "positives", "precision", "recall"]
    return pd.concat(rows, ignore_index=True)[columns]


def choose_weather_weight(curve: pd.DataFrame, *, k: int = 10) -> pd.DataFrame:
    """Highest expected Recall@k for each model; ties keep the smaller weight."""
    part = curve.loc[curve["k"].eq(k)]
    if part.empty:
        raise ValueError(f"No results for k={k}")
    rows = []
    for model, group in part.groupby("weather_model"):
        history = group.loc[group["weather_weight"].eq(0)]
        if len(history) != 1:
            raise ValueError("The curve must include weight 0 (historical ranking)")
        best = group["expected_hits"].max()
        chosen = group.loc[np.isclose(group["expected_hits"], best)].sort_values("weather_weight").iloc[0]
        rows.append({
            "weather_model": model, "k": k, "weather_weight": chosen["weather_weight"],
            "selection_recall": chosen["recall"], "history_recall": history.iloc[0]["recall"],
            "selection_gain_hits": chosen["expected_hits"] - history.iloc[0]["expected_hits"],
            "selection_positives": int(chosen["positives"]),
        })
    return pd.DataFrame(rows)


def inner_selection_data(
    dataset: pd.DataFrame,
    features: list[str],
    builders: Mapping[str, Callable[[], object]],
    *,
    fit_end_year: int,
    selection_end_year: int,
    train_end_year: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Fit temporary weather models on early training years and score later training years.

    The weather weight is chosen on these later training years, so the
    validation years are scored only once. Nothing is saved, and no validation
    or test rows are used.
    """
    if not fit_end_year < selection_end_year <= train_end_year:
        raise ValueError("Need fit_end_year < selection_end_year <= train_end_year")
    year = pd.to_datetime(dataset["date"]).dt.year
    fit = dataset.loc[year <= fit_end_year]
    select = dataset.loc[(year > fit_end_year) & (year <= selection_end_year)]
    if fit.empty or select.empty:
        raise ValueError("Both the fitting and selection years need rows")
    scores = {}
    for name, build in builders.items():
        model = build()
        model.fit(fit[features], fit[TARGET].astype(int))
        scores[name] = model.predict_proba(select[features])[:, 1]
    return fit, select, scores


def paired_day_bootstrap(
    selected: pd.DataFrame,
    *,
    reference: str = HISTORY,
    n_resamples: int = 5000,
    seed: int = 0,
) -> pd.DataFrame:
    """Is a ranking's hit difference from the reference bigger than day-to-day noise?

    Whole prediction dates are resampled, and both rankings use the same dates,
    so weather and reporting that affect every township on a date stay together.
    """
    daily = selected.groupby(["model", "date"])["expected_hits"].sum().unstack("model")
    if reference not in daily.columns:
        raise ValueError(f"Reference ranking {reference!r} is missing")
    differences = daily.drop(columns=reference).sub(daily[reference], axis=0)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(differences), size=(n_resamples, len(differences)))
    rows = []
    for model in differences.columns:
        values = differences[model].to_numpy()
        totals = values[draws].sum(axis=1)
        rows.append({
            "model": model, "net_hits": values.sum(),
            "ci_low": np.percentile(totals, 2.5), "ci_high": np.percentile(totals, 97.5),
            "share_below_zero": float((totals < 0).mean()),
            "days_with_different_hits": int((np.abs(values) > 1e-9).sum()),
        })
    return pd.DataFrame(rows)


def swap_breakdown(detail: pd.DataFrame, signal: pd.DataFrame, rates: pd.Series) -> dict[str, pd.DataFrame]:
    """When a blend changes the historical Top-K: by month, weather-signal strength and historical rank.

    ``detail`` is one ranking's rows from ``swap_comparison``. ``signal`` has
    ``TRM``, ``date`` and ``weather_signal``. Added township-days are grouped by
    how strong their weather signal was; removed ones by their historical rank.
    """
    if detail["model"].nunique() != 1:
        raise ValueError("Pass one ranking at a time")
    frame = detail.merge(signal[[*KEYS, "weather_signal"]], on=KEYS, how="left", validate="one_to_one")
    if frame["weather_signal"].isna().any():
        raise ValueError("Weather signal is missing for some rows")
    frame["month"] = frame["date"].dt.month
    frame["history_rank"] = frame["TRM"].map(rates.rank(ascending=False, method="min"))
    if frame["history_rank"].isna().any():
        raise ValueError("Township has no training rate")
    by_month = frame.groupby("month").agg(
        added=("added_selection_mass", "sum"), gained=("gained_positives", "sum"),
        removed=("removed_selection_mass", "sum"), lost=("lost_positives", "sum"),
    ).reset_index()
    added = frame.loc[frame["added_selection_mass"].gt(0)]
    bins, labels = SIGNAL_BANDS
    by_signal = added.groupby(pd.cut(added["weather_signal"], bins, labels=labels), observed=False).agg(
        added=("added_selection_mass", "sum"), gained=("gained_positives", "sum"),
    ).rename_axis("signal_band").reset_index()
    removed = frame.loc[frame["removed_selection_mass"].gt(0)]
    bins, labels = RANK_BANDS
    by_rank = removed.groupby(pd.cut(removed["history_rank"], bins, labels=labels), observed=False).agg(
        removed=("removed_selection_mass", "sum"), lost=("lost_positives", "sum"),
    ).rename_axis("history_rank_band").reset_index()
    days_changed = int(added["date"].nunique())
    return {"by_month": by_month, "by_signal": by_signal, "by_rank": by_rank,
            "days_changed": pd.DataFrame({"days_changed": [days_changed], "days": [frame["date"].nunique()]})}


def run_summary(townships: pd.DataFrame, *, long_run_days: int = 30) -> pd.DataFrame:
    """More than the single longest run: how many townships get picked, and how many sit in long runs."""
    frame = townships.assign(picked=townships["expected_selections"].gt(0))
    picked = frame.loc[frame["picked"]]
    return pd.DataFrame({
        "townships_selected": frame.groupby("model")["picked"].sum(),
        "longest_run": frame.groupby("model")["certain_no_report_run"].max(),
        "median_longest_run_selected": picked.groupby("model")["certain_no_report_run"].median(),
        f"townships_with_run_{long_run_days}_plus": frame.groupby("model")["certain_no_report_run"].apply(
            lambda runs: int((runs >= long_run_days).sum())
        ),
    }).rename_axis("model").reset_index()

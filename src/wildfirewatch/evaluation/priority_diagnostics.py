from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from wildfirewatch.evaluation.audit import KEYS, TARGET, TIE_DECIMALS

HISTORY = "historical_township_rate"


def selection_weights(predictions: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    frame = predictions[["model", *KEYS, TARGET, "probability"]].copy().reset_index(drop=True)
    if frame.duplicated(["model", *KEYS]).any():
        raise ValueError("Duplicate model/township/date rows")
    frame["weight"] = 0.0
    for _, day in frame.groupby(["model", "date"]):
        scores = day["probability"].round(TIE_DECIMALS)
        count = min(k, len(day))
        cutoff = scores.nlargest(count).iloc[-1]
        above, tied = scores > cutoff, scores == cutoff
        frame.loc[day.index[above], "weight"] = 1.0
        frame.loc[day.index[tied], "weight"] = (count - above.sum()) / tied.sum()
    frame["expected_hits"] = frame["weight"] * frame[TARGET]
    frame["expected_false_alarms"] = frame["weight"] * (1 - frame[TARGET])
    return frame


def swap_comparison(selected: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare selection mass, not a particular random realization of tied ranks."""
    reference = selected.loc[selected["model"].eq(HISTORY), [*KEYS, TARGET, "weight"]]
    reference = reference.rename(columns={"weight": "history_weight", TARGET: "history_target"})
    frame = selected.merge(reference, on=KEYS, how="left", validate="many_to_one")
    if frame["history_weight"].isna().any() or not frame[TARGET].eq(frame["history_target"]).all():
        raise ValueError("Historical ranking and model rows do not align")
    delta = frame["weight"] - frame["history_weight"]
    frame["added_selection_mass"] = delta.clip(lower=0)
    frame["removed_selection_mass"] = (-delta).clip(lower=0)
    frame["gained_positives"] = frame["added_selection_mass"] * frame[TARGET]
    frame["lost_positives"] = frame["removed_selection_mass"] * frame[TARGET]
    frame["net_positives"] = frame["gained_positives"] - frame["lost_positives"]
    totals = frame.groupby("model").agg(
        gained_positives=("gained_positives", "sum"), lost_positives=("lost_positives", "sum"),
        net_positives=("net_positives", "sum"), added_selection_mass=("added_selection_mass", "sum"),
        removed_selection_mass=("removed_selection_mass", "sum"),
    ).reset_index()
    return totals, frame


def yearly_results(selected: pd.DataFrame) -> pd.DataFrame:
    result = selected.assign(year=selected["date"].dt.year).groupby(["model", "year"]).agg(
        positives=(TARGET, "sum"), expected_hits=("expected_hits", "sum"), selections=("weight", "sum"),
    ).reset_index()
    result["precision"] = result["expected_hits"] / result["selections"]
    result["recall"] = result["expected_hits"] / result["positives"].replace(0, np.nan)
    return result


def longest_run(dates: pd.Series, active: pd.Series) -> int:
    """Count consecutive calendar days; winter gaps break a run."""
    ordered = pd.DataFrame({"date": dates.to_numpy(), "active": active.to_numpy()}).sort_values("date")
    previous = None
    length = longest = 0
    for day, flag in ordered.itertuples(index=False, name=None):
        consecutive = previous is not None and day - previous == pd.Timedelta(days=1)
        length = (length + 1 if consecutive else 1) if flag else 0
        longest = max(longest, length)
        previous = day
    return longest


def township_results(selected: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, trm), group in selected.groupby(["model", "TRM"]):
        y, weight = group[TARGET], group["weight"]
        # Bounds avoid inventing a run of alerts from fractional tie weights.
        certain = weight.eq(1)
        possible = weight.gt(0)
        rows.append({
            "model": model, "TRM": trm, "positives": int(y.sum()),
            "expected_selections": weight.sum(), "expected_hits": group["expected_hits"].sum(),
            "expected_false_alarms": group["expected_false_alarms"].sum(),
            "recall": group["expected_hits"].sum() / y.sum() if y.sum() else np.nan,
            "certain_no_report_run": longest_run(group["date"], certain & y.eq(0)),
            "possible_no_report_run": longest_run(group["date"], possible & y.eq(0)),
        })
    history = train.groupby("TRM")[TARGET].agg(train_positive_days="sum", train_days="size")
    return pd.DataFrame(rows).merge(history, on="TRM", validate="many_to_one")


def history_group_results(selected: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    rates = train.groupby("TRM")[TARGET].mean()
    frame = selected.copy()
    frame["training_rate"] = frame["TRM"].map(rates)
    if frame["training_rate"].isna().any():
        raise ValueError("Township has no training history")
    frame["history_group"] = np.where(frame["training_rate"].eq(0), "no_training_reports", "training_reports")
    result = frame.groupby(["model", "history_group"]).agg(
        townships=("TRM", "nunique"), positives=(TARGET, "sum"),
        expected_hits=("expected_hits", "sum"), selections=("weight", "sum"),
    ).reset_index()
    result["recall"] = result["expected_hits"] / result["positives"].replace(0, np.nan)
    return result


def map_tie_key(day_index: int, township_index: int) -> int:
    # The integer hash in Changgun's HTML: day and township indices both matter.
    mask = 0xFFFFFFFF
    x = (((day_index + 1) * 0x9E3779B1) ^ ((township_index + 1) * 0x85EBCA77)) & mask
    x ^= x >> 16
    x = (x * 0x7FEB352D) & mask
    x ^= x >> 15
    x = (x * 0x846CA68B) & mask
    return (x ^ (x >> 16)) & mask


def compare_map_payload(path: Path, validation: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the supplied HTML's data; do not execute its scripts."""
    html = path.read_text()
    marker = "var data = "
    if marker not in html:
        raise ValueError("Could not find the map data payload")
    payload, _ = json.JSONDecoder().raw_decode(html.split(marker, 1)[1])
    dates = pd.to_datetime(payload["dates"])
    trms = payload["trms"]
    if not np.array_equal(pd.to_datetime(payload["next_dates"]), dates + pd.Timedelta(days=1)):
        raise ValueError("Map target dates are not prediction date + 1")
    if dates.duplicated().any() or len(set(trms)) != len(trms):
        raise ValueError("Duplicate map dates or township IDs")
    y_map = np.zeros((len(dates), len(trms)), dtype=int)
    for d, fire_indices in enumerate(payload["fires"]):
        y_map[d, fire_indices] = 1
    rows, selections = [], []
    for entry in payload["models"]:
        name = entry["key"]
        part = validation.loc[validation["model"].eq(name)]
        expected_keys = pd.MultiIndex.from_product([trms, dates], names=KEYS)
        if len(pd.MultiIndex.from_frame(part[KEYS]).symmetric_difference(expected_keys)):
            raise ValueError(f"Map and saved prediction keys differ: {name}")
        y = part.pivot(index="date", columns="TRM", values=TARGET).reindex(index=dates, columns=trms).to_numpy()
        saved = part.pivot(index="date", columns="TRM", values="probability").reindex(index=dates, columns=trms).to_numpy()
        scores = np.asarray(entry["scores"], dtype=float)
        if not np.isfinite(scores).all() or not np.array_equal(y, y_map):
            raise ValueError(f"Invalid scores or mismatched map targets: {name}")
        if not np.allclose(saved, scores, atol=5.00001e-6, rtol=0):
            raise ValueError(f"Map scores differ beyond five-decimal rounding: {name}")
        actual = np.zeros_like(y, dtype=int)
        for d in range(len(dates)):
            keys = [map_tie_key(d, i) for i in range(len(trms))]
            if len(set(keys)) != len(keys):
                raise ValueError("Map tie hash collision; inspect JavaScript ranking")
            chosen = sorted(range(len(trms)), key=lambda i: (-scores[d, i], keys[i]))[:payload["top_k"]]
            actual[d, chosen] = 1
        threshold_mismatches = None
        threshold_details = {}
        flags = labels = None
        if "threshold_flags" in entry:
            labels = part.pivot(index="date", columns="TRM", values="pred_validation_max_f1").reindex(index=dates, columns=trms).to_numpy()
            flags = np.array([[int(c) for c in row] for row in entry["threshold_flags"]])
            threshold_mismatches = int((labels != flags).sum())
            threshold_details = {
                "map_threshold_alerts": int(flags.sum()), "current_threshold_alerts": int(labels.sum()),
                "extra_map_alerts": int(((flags == 1) & (labels == 0)).sum()),
                "missing_map_alerts": int(((flags == 0) & (labels == 1)).sum()),
                "compatible_cutoff_above": saved[flags == 0].max() if (flags == 0).any() else np.nan,
                "compatible_cutoff_at_most": saved[flags == 1].min() if (flags == 1).any() else np.nan,
                "matching_001_grid_cutoffs": ";".join(
                    f"{t:.2f}" for t in np.linspace(0.01, 0.99, 99) if np.array_equal(saved >= t, flags)
                ),
            }
        hits = int((actual * y).sum())
        rows.append({
            "model": name, "k": payload["top_k"], "map_hits": hits,
            "map_recall": hits / y.sum(), "map_precision": hits / actual.sum(),
            "payload_expected_recall": entry["daily_recall"],
            "max_score_rounding_difference": np.abs(saved - scores).max(),
            "threshold_label_mismatches": threshold_mismatches,
            **threshold_details,
        })
        flat = pd.DataFrame({
            "model": name, "date": np.repeat(dates, len(trms)), "TRM": np.tile(trms, len(dates)),
            "map_selected": actual.ravel(), TARGET: y.ravel(),
        })
        if flags is not None:
            flat["map_threshold_selected"] = flags.ravel()
            flat["current_threshold_selected"] = labels.ravel()
        selections.append(flat)
    return pd.DataFrame(rows), pd.concat(selections, ignore_index=True)

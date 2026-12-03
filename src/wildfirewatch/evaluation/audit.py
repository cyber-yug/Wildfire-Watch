from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score

from wildfirewatch.models.thresholds import select_threshold_max_f1
from wildfirewatch.utils.identifiers import pad_ats_trm

TARGET = "reported_next_day"
KEYS = ["TRM", "date"]
TIE_DECIMALS = 12


def prepare_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    required = {*KEYS, TARGET, "model", "split", "probability", "pred_validation_max_f1"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    frame = frame.copy()
    if frame[list(required)].isna().any().any():
        raise ValueError("Predictions contain missing values")
    if set(frame["split"]) != {"train", "validation"}:
        raise ValueError("The audit requires train and validation predictions only")
    frame["TRM"] = pad_ats_trm(frame["TRM"])
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    if not frame["TRM"].str.fullmatch(r"\d{6}").fillna(False).all():
        raise ValueError("Invalid township ID")
    if not frame["date"].eq(frame["date"].dt.normalize()).all():
        raise ValueError("Prediction dates must be calendar dates without times")
    if frame.duplicated(["model", *KEYS]).any():
        raise ValueError("Duplicate model/township/date rows")
    for column in [TARGET, "pred_validation_max_f1"]:
        if not frame[column].isin([0, 1]).all():
            raise ValueError(f"{column} must be binary")
    p = frame["probability"]
    if not (np.isfinite(p) & p.between(0, 1)).all():
        raise ValueError("Invalid predicted probabilities")

    reference = None
    for _, group in frame.groupby("model"):
        aligned = group[[*KEYS, "split", TARGET]].sort_values(KEYS).reset_index(drop=True)
        if reference is None:
            reference = aligned
        elif not aligned.equals(reference):
            raise ValueError("Models have different dates, townships, splits or targets")
    train = frame.loc[frame["split"].eq("train"), "date"]
    validation = frame.loc[frame["split"].eq("validation"), "date"]
    if train.max() >= validation.min():
        raise ValueError("Training and validation dates overlap")
    return frame


def next_day_targets(validation: pd.DataFrame, fires: pd.DataFrame) -> pd.DataFrame:
    """Look forward from each prediction date, independently of the dataset builder."""
    events = fires[["TRM", "reported_datetime"]].copy()
    events["TRM"] = pad_ats_trm(events["TRM"])
    events = events.loc[events["TRM"].isin(validation["TRM"].unique())]
    events["target_date"] = pd.to_datetime(
        events["reported_datetime"], errors="coerce"
    ).dt.normalize()
    if events["target_date"].isna().any():
        raise ValueError("Unparseable report dates in study-area records")
    events = events[["TRM", "target_date"]].drop_duplicates().assign(rebuilt_target=1)
    result = validation[[*KEYS, TARGET]].copy()
    result["target_date"] = result["date"] + pd.Timedelta(days=1)
    result = result.merge(events, on=["TRM", "target_date"], how="left", validate="one_to_one")
    result["rebuilt_target"] = result["rebuilt_target"].fillna(0).astype(int)
    return result


def metric_audit(validation: pd.DataFrame, recorded: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in validation.groupby("model"):
        y, p = group[TARGET], group["probability"]
        saved = recorded.loc[recorded["model"].eq(model) & recorded["split"].eq("validation")]
        if len(saved) != 1:
            raise ValueError(f"Expected one recorded validation metric row for {model}")
        ap = average_precision_score(y, p)
        brier = float(((p - y) ** 2).mean())
        day_scores = group.groupby("date")["probability"].transform("mean")
        rows.append({
            "model": model, "n_rows": len(group), "positives": int(y.sum()),
            "actual_rate": y.mean(), "mean_probability": p.mean(),
            "average_precision": ap, "brier": brier,
            "ap_difference": ap - saved.iloc[0]["average_precision"],
            "brier_difference": brier - saved.iloc[0]["brier"],
            "brier_library_difference": brier - brier_score_loss(y, p),
            "day_only_ap": average_precision_score(y, day_scores),
        })
    return pd.DataFrame(rows)


def probability_errors(validation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in validation.groupby("model"):
        total_error = ((group["probability"] - group[TARGET]) ** 2).sum()
        for label, part in group.groupby(TARGET):
            p = part["probability"]
            error = (p - label) ** 2
            rows.append({
                "model": model, "target": label, "n_rows": len(part),
                "mean_score": p.mean(), "median_score": p.median(),
                "mean_squared_error": error.mean(),
                "share_of_total_error": error.sum() / total_error if total_error else np.nan,
            })
    return pd.DataFrame(rows)


def reliability_table(validation: pd.DataFrame) -> pd.DataFrame:
    frame = validation.copy()
    frame["bin"] = pd.cut(frame["probability"], np.linspace(0, 1, 11), include_lowest=True)
    return frame.groupby(["model", "bin"], observed=True).agg(
        n_rows=(TARGET, "size"), positives=(TARGET, "sum"),
        mean_probability=("probability", "mean"), observed_rate=(TARGET, "mean"),
    ).reset_index()


def threshold_audit(validation: pd.DataFrame, recorded: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in validation.groupby("model"):
        y, p = group[TARGET], group["probability"]
        chosen = select_threshold_max_f1(y, p)
        # Cumulative counts give an independent check of the PR-curve search.
        counts = group.groupby("probability")[TARGET].agg(positives="sum", total="size")
        tp = counts["positives"].iloc[::-1].cumsum().iloc[::-1]
        selected = counts["total"].iloc[::-1].cumsum().iloc[::-1]
        scores = 2 * tp / (selected + y.sum())
        saved_row = recorded.loc[
            recorded["model"].eq(model) & recorded["split"].eq("validation")
            & recorded["threshold_rule"].eq("validation_max_f1")
        ]
        if len(saved_row) != 1:
            raise ValueError(f"Expected one recorded max-F1 row for {model}")
        saved_row = saved_row.iloc[0]
        saved = group["pred_validation_max_f1"]
        rows.append({
            "model": model, "code_threshold": chosen["threshold"],
            "independent_threshold": scores.idxmax(), "recorded_threshold": saved_row["threshold"],
            "code_f1": chosen["f1"], "independent_max_f1": scores.max(),
            "saved_prediction_f1": f1_score(y, saved, zero_division=0),
            "recorded_f1": saved_row["f1"],
            "recorded_selection_f1": saved_row["selection_f1_on_validation"],
            "label_mismatches": int(((p >= chosen["threshold"]).astype(int) != saved).sum()),
            "recorded_threshold_mismatches": int(((p >= saved_row["threshold"]).astype(int) != saved).sum()),
        })
    return pd.DataFrame(rows)


def daily_prioritization(validation: pd.DataFrame, k_values=(5, 10, 20)) -> pd.DataFrame:
    """Micro precision/recall, averaging over random choices within boundary ties."""
    if any(not isinstance(k, int) or k < 1 for k in k_values):
        raise ValueError("k must be a positive integer")
    if validation.duplicated(["model", *KEYS]).any():
        raise ValueError("Duplicate model/township/date rows")
    rows = []
    for model, group in validation.groupby("model"):
        total_positive = group[TARGET].sum()
        days = list(group.groupby("date"))
        for k in k_values:
            hits = random_hits = 0.0
            selections = ambiguous_days = largest_tie = 0
            for _, day in days:
                # Match the tie convention in Changgun's ranking code.
                scores = day["probability"].round(TIE_DECIMALS)
                y = day[TARGET]
                count = min(k, len(day))
                cutoff = scores.nlargest(count).iloc[-1]
                above, tied = scores > cutoff, scores == cutoff
                remaining = count - int(above.sum())
                hits += y[above].sum() + y[tied].sum() * remaining / int(tied.sum())
                random_hits += y.sum() * count / len(day)
                # No-report days still use monitoring capacity.
                selections += count
                if tied.sum() > remaining:
                    ambiguous_days += 1
                    largest_tie = max(largest_tie, int(tied.sum()))
            rows.append({
                "model": model, "k": k, "n_days": len(days), "selections": selections,
                "positives": int(total_positive), "expected_hits": hits,
                "precision": hits / selections, "recall": hits / total_positive if total_positive else np.nan,
                "random_precision": random_hits / selections,
                "random_recall": random_hits / total_positive if total_positive else np.nan,
                "lift_vs_random": hits / random_hits if random_hits else np.nan,
                "ambiguous_days": ambiguous_days, "largest_boundary_tie": largest_tie,
            })
    return pd.DataFrame(rows)


def historical_predictions(train: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    """A fixed township ranking learned only from training township-days."""
    if train.empty or validation.empty or train["date"].max() >= validation["date"].min():
        raise ValueError("Historical rates need nonempty, strictly earlier training data")
    if train.duplicated(KEYS).any() or validation.duplicated(KEYS).any():
        raise ValueError("Historical rates require one row per township/date")
    rates = train.groupby("TRM")[TARGET].mean()
    frame = validation.copy()
    frame["probability"] = frame["TRM"].map(rates)
    if frame["probability"].isna().any():
        raise ValueError("Validation township has no training history")
    frame["model"] = "historical_township_rate"
    return frame

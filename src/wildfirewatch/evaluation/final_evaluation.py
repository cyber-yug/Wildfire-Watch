"""Shared pieces of the one-shot final evaluation.

The same code scores either the validation years (a dry run that should
reproduce the validation results) or the reserved test years. The test run is
guarded by a lock file, so a second one needs a written reason.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from wildfirewatch.evaluation.alert_budget import alerts_per_day
from wildfirewatch.evaluation.audit import KEYS, TARGET, TIE_DECIMALS, daily_prioritization
from wildfirewatch.evaluation.calibration import undo_balanced_weighting
from wildfirewatch.evaluation.metrics import threshold_dependent_metrics
from wildfirewatch.evaluation.ranking import budget_cutoff
from wildfirewatch.models.thresholds import select_threshold_max_f1

MODES = ("validation", "test")
CUTOFF_TOLERANCE = 1e-6
# Blue is B10, the next three are LR, DT and RF. The township list is drawn in gray.
CURVE_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
LIST_COLOR = "#777777"


def scored_years(mode: str, split: dict) -> tuple[int, int]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode == "validation":
        return int(split["train_end_year"]) + 1, int(split["validation_end_year"])
    return int(split["test_start_year"]), int(split["test_end_year"])


def list_years(first: int, train_end: int, scored: tuple[int, int]) -> list[tuple[int, int]]:
    """Years behind each historical township list.

    The agreed list stops at the last training year. A second list uses every
    year before the scored period, so the test comparison isn't two years old.
    They are the same thing for the validation years.
    """
    periods = [(first, train_end)]
    up_to_date = (first, scored[0] - 1)
    if up_to_date not in periods:
        periods.append(up_to_date)
    return periods


def check_rows(frame: pd.DataFrame, expected: dict) -> None:
    """Make sure the scored years are complete before using them."""
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate township/date rows")
    found = {"n_rows": len(frame), "n_positive": int(frame[TARGET].sum())}
    wanted = {"n_rows": int(expected["n_rows"]), "n_positive": int(expected["n_positive"])}
    if found != wanted:
        raise ValueError(f"Scored years have {found}, but config says {wanted}")


def check_cutoff(scores, n_days: int, *, per_day: int, frozen: float) -> float:
    """Stop if this model doesn't give the cutoff the team agreed on."""
    derived = budget_cutoff(scores, per_day * n_days)
    if abs(derived - frozen) > CUTOFF_TOLERANCE:
        raise ValueError(
            f"This model gives a cutoff of {derived:.9f} on the cutoff years, not the agreed {frozen:.9f}. "
            "It isn't the agreed model (or the data or package versions differ)."
        )
    return derived


def check_same_scores(ours, saved) -> None:
    """Stop if a saved model isn't the one the team agreed on."""
    ours = np.asarray(ours, dtype=float)
    saved = np.asarray(saved, dtype=float)
    difference = float(np.max(np.abs(ours - saved)))
    # Written this way so a missing score (NaN) also stops the run.
    if not difference <= CUTOFF_TOLERANCE:
        raise ValueError(f"The saved model's scores differ from the agreed model's by up to {difference:.6f}")


def check_same_features(before: pd.DataFrame, after: pd.DataFrame, columns: list[str]) -> None:
    """Adding later years must not change any earlier feature."""
    left = before.set_index(KEYS)[columns].sort_index()
    right = after.set_index(KEYS)[columns].sort_index()
    if not left.index.equals(right.index):
        raise ValueError("The earlier years have different rows")
    changed = []
    for column in columns:
        if not np.allclose(left[column], right[column], rtol=0, atol=1e-9, equal_nan=True):
            changed.append(column)
    if changed:
        raise ValueError(f"Features of earlier years changed after adding later years: {changed}")


def check_lock(lock_path: Path, rerun_reason: str | None) -> list[dict]:
    """Refuse a repeat test run unless a reason is given. Returns the earlier run records."""
    if not lock_path.exists():
        return []
    history = json.loads(lock_path.read_text())["runs"]
    if not rerun_reason or not rerun_reason.strip():
        raise PermissionError(
            f"The test set was already scored on {history[-1]['utc']} ({history[-1]['model']}). "
            "Rerun only to fix a bug, and pass --rerun-reason to record why."
        )
    return history


def write_lock(lock_path: Path, previous: list[dict], record: dict) -> None:
    record = dict(record)
    record["utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps({"runs": previous + [record]}, indent=2, default=str) + "\n")


def uses_balanced_weights(model) -> bool:
    """True if the model, or any step of a pipeline, was fitted with balanced class weights."""
    if not hasattr(model, "get_params"):
        return False
    for key, value in model.get_params(deep=True).items():
        if key.endswith("class_weight") and str(value).startswith("balanced"):
            return True
    return False


def score_summary(name: str, y, p, *, train_rate: float, balanced: bool) -> dict:
    """AP, ROC-AUC and Brier. Balanced models get their Brier after the odds correction too.

    ``train_rate`` is the report rate in the years this model was fitted on.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    corrected = np.nan
    if balanced:
        corrected = float(np.mean((undo_balanced_weighting(p, train_rate) - y) ** 2))
    return {
        "model": name, "n_rows": len(y), "positives": int(y.sum()), "positive_rate": float(y.mean()),
        "average_precision": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
        "mean_score": float(p.mean()), "brier": float(np.mean((p - y) ** 2)),
        "brier_corrected": corrected,
        "brier_always_training_rate": float(np.mean((train_rate - y) ** 2)),
    }


def max_f1_threshold(y, p) -> float:
    """Threshold with the best F1 on these rows, on scores rounded like the rankings."""
    rounded = np.round(np.asarray(p, dtype=float), TIE_DECIMALS)
    return round(select_threshold_max_f1(y, rounded)["threshold"], TIE_DECIMALS)


def threshold_rows(name: str, y, p, thresholds: dict[str, float]) -> list[dict]:
    """Precision, recall, F1 and the confusion matrix at thresholds fixed before scoring.

    Scores are rounded like the rankings. A random forest's scores can differ in
    the last digit between runs, and that must not move a row across a threshold.
    """
    p = np.round(np.asarray(p, dtype=float), TIE_DECIMALS)
    rows = []
    for rule, threshold in thresholds.items():
        row = {"model": name, "rule": rule}
        row.update(threshold_dependent_metrics(y, p, threshold=round(float(threshold), TIE_DECIMALS)))
        rows.append(row)
    return rows


def _alert_table(selected: pd.DataFrame, year: str) -> pd.DataFrame:
    rows = selected.groupby("model").agg(days=("date", "nunique"), positives=(TARGET, "sum"),
                                         alerts=("weight", "sum"), hits=("expected_hits", "sum"))
    rows["alerts_per_day"] = rows["alerts"] / rows["days"]
    rows["missed"] = rows["positives"] - rows["hits"]
    rows["recall"] = rows["hits"] / rows["positives"]
    rows["precision"] = rows["hits"] / rows["alerts"]
    rows = rows.join(alerts_per_day(selected).set_index("model")).reset_index()
    rows["year"] = year
    return rows


def alert_results(selected: pd.DataFrame) -> pd.DataFrame:
    """Alerts, hits, recall and precision for each ranking, overall and per year."""
    tables = [_alert_table(selected, "all")]
    for year, part in selected.groupby(selected["date"].dt.year):
        tables.append(_alert_table(part, str(year)))
    return pd.concat(tables, ignore_index=True)


def topk_by_year(rankings: pd.DataFrame, k_values=(5, 10, 20)) -> pd.DataFrame:
    """Daily Precision/Recall@K for each ranking, overall and per year."""
    tables = [daily_prioritization(rankings, k_values).assign(year="all")]
    for year, part in rankings.groupby(rankings["date"].dt.year):
        tables.append(daily_prioritization(part, k_values).assign(year=str(year)))
    return pd.concat(tables, ignore_index=True)


def plot_curves(y, scores: dict[str, np.ndarray], dest: Path, *, title: str, reference: str) -> Path:
    """PR and ROC curves over all township-days. ``reference`` is drawn as a gray dashed line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y = np.asarray(y).astype(int)
    fig, (pr_ax, roc_ax) = plt.subplots(1, 2, figsize=(13, 5.6), constrained_layout=True)
    colors = list(CURVE_COLORS)
    top = 0.0
    for name, p in scores.items():
        if name == reference:
            color, line = LIST_COLOR, "--"
        else:
            color, line = colors.pop(0), "-"
        precision, recall, _ = precision_recall_curve(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        # Precision at very low recall is one or two alerts, so it doesn't set the axis.
        top = max(top, float(precision[recall >= 0.05].max()))
        pr_ax.step(recall, precision, where="post", linewidth=2, color=color, linestyle=line,
                   label=f"{name} (AP {average_precision_score(y, p):.3f})")
        roc_ax.plot(fpr, tpr, linewidth=2, color=color, linestyle=line,
                    label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
    pr_ax.axhline(y.mean(), color="#bbbbbb", linestyle=":", linewidth=1, label=f"Random ({y.mean():.2%})")
    roc_ax.plot([0, 1], [0, 1], color="#bbbbbb", linestyle=":", linewidth=1, label="Random")
    pr_ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, min(1.0, top * 1.1)), title="Precision-recall")
    roc_ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.01), title="ROC")
    pr_ax.legend(fontsize=8, frameon=False, loc="upper right")
    roc_ax.legend(fontsize=8, frameon=False, loc="lower right")
    for ax in (pr_ax, roc_ax):
        ax.grid(color="#e8e8e8", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=13)
    fig.savefig(dest, dpi=200)
    plt.close(fig)
    return dest

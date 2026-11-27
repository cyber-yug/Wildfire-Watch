from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from wildfirewatch.utils.paths import project_config, resolve_path


MODEL_LABELS = {
    "baseline": "Seasonal baseline",
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}
THRESHOLD_RULE = "validation_max_f1"
SELECTION_NOTE = (
    "Thresholds selected and evaluated on the same validation data; "
    "performance may be optimistic."
)


def normalize_confusion_rows(matrix: np.ndarray) -> np.ndarray:
    """Return fractions within each actual class; absent classes remain NaN."""
    matrix = np.asarray(matrix, dtype=float)
    totals = matrix.sum(axis=1, keepdims=True)
    return np.divide(matrix, totals, out=np.full_like(matrix, np.nan), where=totals > 0)


def _load_validation_metrics(metrics_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    independent = pd.read_csv(metrics_dir / "threshold_independent_metrics.csv")
    dependent = pd.read_csv(metrics_dir / "threshold_dependent_metrics.csv")
    # Metric exports also contain train rows, and may contain test rows after a
    # later final evaluation. This presentation always uses validation only.
    independent = independent.loc[independent["split"] == "validation"].copy()
    dependent = dependent.loc[
        (dependent["split"] == "validation")
        & (dependent["threshold_rule"] == THRESHOLD_RULE)
    ].copy()
    if independent.empty or dependent.empty:
        raise ValueError("No validation metrics found. Run scripts/09_evaluate_models.py first.")
    for frame in (independent, dependent):
        if frame["model"].duplicated().any():
            raise ValueError("Expected exactly one validation row per model and metric group.")
    if set(independent["model"]) != set(dependent["model"]):
        raise ValueError("Independent and dependent metrics list different models.")
    independent = independent.set_index("model")
    dependent = dependent.set_index("model").loc[independent.index]
    cells = dependent[["tn", "fp", "fn", "tp"]].to_numpy(dtype=float)
    if not np.isfinite(cells).all() or (cells < 0).any() or (cells != np.floor(cells)).any():
        raise ValueError("Confusion-matrix counts must be finite nonnegative integers.")
    positives = dependent["fn"] + dependent["tp"]
    negatives = dependent["tn"] + dependent["fp"]
    if not (
        (positives == independent["n_true_positive"]).all()
        and (negatives == independent["n_true_negative"]).all()
        and ((positives + negatives) == independent["n_rows"]).all()
    ):
        raise ValueError("Confusion-matrix counts do not match the validation metric totals.")
    if independent[["n_rows", "n_true_positive", "n_true_negative"]].nunique().max() != 1:
        raise ValueError("Models must be evaluated on the same validation class counts.")
    return independent, dependent


def _plot_confusion_panels(dependent: pd.DataFrame, dest: Path, *, normalized: bool) -> None:
    n_cols = min(2, len(dependent))
    n_rows = (len(dependent) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11, 4 * n_rows + 1.5), squeeze=False)
    vmax = 1.0 if normalized else max(1, dependent[["tn", "fp", "fn", "tp"]].to_numpy().max())
    image = None
    for ax, (name, row) in zip(axes.flat, dependent.iterrows()):
        counts = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]], dtype=float)
        values = normalize_confusion_rows(counts) if normalized else counts
        image = ax.imshow(np.ma.masked_invalid(values), cmap="Blues", vmin=0, vmax=vmax)
        for i in range(2):
            for j in range(2):
                value = values[i, j]
                label = "n/a" if not np.isfinite(value) else (f"{value:.1%}" if normalized else f"{value:,.0f}")
                ax.text(j, i, label, ha="center", va="center", fontsize=16,
                        color="white" if np.isfinite(value) and value > vmax / 2 else "#172b3a")
        ax.set_xticks([0, 1], ["No report", "Report"])
        ax.set_yticks([0, 1], ["No report", "Report"])
        ax.set_xlabel("Predicted next-day report")
        ax.set_ylabel("Actual next-day report")
        ax.set_title(f"{MODEL_LABELS.get(name, name)}\nThreshold: {row['threshold']:.6f}", fontsize=12)
    for ax in list(axes.flat)[len(dependent):]:
        ax.set_visible(False)
    kind = "Within each actual class" if normalized else "Township-day counts"
    fig.suptitle(f"Initial validation: 2021-2022\n{kind} | Validation-selected max-F1 thresholds", fontsize=15, y=0.98)
    detail = (
        "Each row sums to 100%. Bottom row: missed reports (left) and recall (right)."
        if normalized else "Bottom row: missed reports (left) and detected reports (right)."
    )
    fig.text(0.5, 0.065, detail, ha="center", fontsize=10)
    fig.text(0.5, 0.035, SELECTION_NOTE, ha="center", fontsize=9, color="#4c5863")
    fig.subplots_adjust(left=0.10, right=0.85, bottom=0.15, top=0.86, hspace=0.52, wspace=0.45)
    cax = fig.add_axes([0.90, 0.25, 0.018, 0.49])
    bar = fig.colorbar(image, cax=cax)
    if normalized:
        bar.set_ticks([0, .25, .5, .75, 1], labels=["0%", "25%", "50%", "75%", "100%"])
    bar.set_label("Share of actual class" if normalized else "Township-days")
    fig.savefig(dest, dpi=200)
    plt.close(fig)


def plot_validation_summary(
    metrics_dir: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    """Recreate AP, count and row-normalized plots from saved validation metrics.

    Does not load models, raw data or predictions, or perform model selection.
    """
    outputs = resolve_path(project_config()["paths"]["outputs"])
    metrics_dir = Path(metrics_dir) if metrics_dir is not None else outputs / "metrics"
    output_dir = Path(output_dir) if output_dir is not None else outputs / "figures"
    independent, dependent = _load_validation_metrics(metrics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "average_precision": output_dir / "validation_ap_comparison.png",
        "confusion_counts": output_dir / "validation_confusion_matrices.png",
        "confusion_normalized": output_dir / "validation_confusion_matrices_normalized.png",
    }
    ranked = independent.sort_values("average_precision")
    fig, ax = plt.subplots(figsize=(8.5, 4.7))
    bars = ax.barh([MODEL_LABELS.get(name, name) for name in ranked.index], ranked["average_precision"], color="#3977a8")
    ax.bar_label(bars, fmt="%.5f", padding=5)
    positive_rate = float(ranked["n_true_positive"].iloc[0] / ranked["n_rows"].iloc[0])
    ax.axvline(positive_rate, color="#737373", linestyle="--", label=f"Positive rate: {positive_rate:.3%}")
    ax.set_xlim(0, max(float(ranked["average_precision"].max()), positive_rate, .001) * 1.35)
    ax.set_title("Initial validation: 2021-2022")
    ax.set_xlabel("Average precision (AP); higher is better")
    ax.legend(loc="lower right")
    fig.text(.5, .025, "AP summarizes ranking across thresholds; it does not use the selected max-F1 cutoff.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, .06, 1, 1])
    fig.savefig(paths["average_precision"], dpi=200)
    plt.close(fig)
    order = [name for name in MODEL_LABELS if name in dependent.index]
    order += sorted(set(dependent.index) - set(order))
    dependent = dependent.loc[order]
    _plot_confusion_panels(dependent, paths["confusion_counts"], normalized=False)
    _plot_confusion_panels(dependent, paths["confusion_normalized"], normalized=True)
    return paths


def plot_roc_comparison(
    named_scores: dict[str, tuple],
    dest: Path | None = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(6, 6))
    for name, (y_true, y_prob) in named_scores.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC comparison")
    ax.legend()
    dest = dest or resolve_path(project_config()["paths"]["outputs"]) / "figures" / "roc_comparison.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return dest


CURVE_COLORS = {
    "baseline": "#999999", "logistic_regression": "#BB7447", "decision_tree": "#3D768A",
    "random_forest": "#796DA4", "historical_township_rate": "#47784E",
}


def plot_ranking_curves(predictions: pd.DataFrame, dest: Path) -> Path:
    """Validation PR and ROC curves for each model plus the historical township rate.

    ``predictions`` is the validated prediction table (train and validation
    rows only). The historical rate uses training rows only.
    """
    from wildfirewatch.evaluation.audit import TARGET, historical_predictions

    if set(predictions["split"]) - {"train", "validation"}:
        raise ValueError("Ranking curves use train and validation rows only")
    reference = predictions.loc[predictions["model"].eq("baseline")]
    history = historical_predictions(
        reference.loc[reference["split"].eq("train")], reference.loc[reference["split"].eq("validation")]
    )
    validation = pd.concat([predictions.loc[predictions["split"].eq("validation")], history], ignore_index=True)
    labels = {**MODEL_LABELS, "historical_township_rate": "Historical township rate"}
    fig, (pr_ax, roc_ax) = plt.subplots(1, 2, figsize=(13, 5.6), constrained_layout=True)
    prevalence = float(validation.loc[validation["model"].eq("baseline"), TARGET].mean())
    for name in [*MODEL_LABELS, "historical_township_rate"]:
        part = validation.loc[validation["model"].eq(name)]
        if part.empty:
            continue
        y, p = part[TARGET].to_numpy(), part["probability"].to_numpy()
        precision, recall, _ = precision_recall_curve(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        style = "--" if name == "historical_township_rate" else "-"
        pr_ax.step(recall, precision, where="post", linestyle=style, color=CURVE_COLORS.get(name),
                   label=f"{labels.get(name, name)} (AP {average_precision_score(y, p):.4f})")
        roc_ax.plot(fpr, tpr, linestyle=style, color=CURVE_COLORS.get(name),
                    label=f"{labels.get(name, name)} (AUC {roc_auc_score(y, p):.3f})")
    pr_ax.axhline(prevalence, color="#555555", linestyle=":", linewidth=1, label=f"Random ({prevalence:.3%})")
    pr_ax.set(xlabel="Recall", ylabel="Precision", ylim=(0, 0.1), title="Precision-recall (y-axis cut at 10%)")
    roc_ax.plot([0, 1], [0, 1], color="#555555", linestyle=":", linewidth=1, label="Random")
    roc_ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    pr_ax.legend(fontsize=8, frameon=False)
    roc_ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("Validation 2021-2022: ranking across all township-days", fontsize=14)
    fig.text(0.5, -0.02, "These curves pool all township-days. They do not show daily Top-K selection.",
             ha="center", fontsize=9, color="#4c5863")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return dest

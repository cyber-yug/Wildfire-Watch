from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

from wildfirewatch.utils.paths import project_config, resolve_path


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

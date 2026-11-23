from __future__ import annotations

from pathlib import Path

import pandas as pd

from wildfirewatch.utils.paths import model_config


def write_validation_report(
    *,
    dest: Path,
    independent: pd.DataFrame,
    dependent: pd.DataFrame,
    split_counts_table: pd.DataFrame,
    selected_thresholds: dict[str, dict[str, float]],
    evaluate_test: bool,
    class_weight_note: str,
    test_policy: str,
) -> Path:
    cfg = model_config()
    lines = [
        "# Validation report",
        "",
        "This report is written only after models have been scored on the **validation**",
        "period. It does not contain fabricated placeholder metrics.",
        "",
        "## Model configuration",
        "",
        f"- Target: `{cfg.get('target')}`",
        f"- Class weight: `{cfg.get('class_weight')}`",
        f"- Logistic regression: `{cfg.get('logistic_regression')}`",
        f"- Decision tree: `{cfg.get('decision_tree')}`",
        f"- Random forest: `{cfg.get('random_forest')}`",
        f"- Baseline: `{cfg.get('baseline')}`",
        f"- Threshold default: `{cfg.get('threshold', {}).get('default', 0.5)}`",
        f"- Threshold selection: `{cfg.get('threshold', {}).get('selection', 'max_f1')}` on validation only",
        "",
        "## Dataset sizes",
        "",
        split_counts_table.to_string(index=False),
        "",
        "## Class imbalance and calibration",
        "",
        class_weight_note,
        "",
        "Positive rates near 0.5% mean **accuracy is a poor headline metric**. Prefer",
        "PR-AUC / average precision, precision, recall, and F1. Brier score is reported",
        "as a calibration diagnostic, not as a claim that scores are probabilities.",
        "",
        "## Test-set protection",
        "",
        test_policy,
        f"- This run requested test evaluation: `{evaluate_test}`",
        "",
        "## Selected validation thresholds (max F1)",
        "",
    ]
    thresh_rows = [
        {
            "model": name,
            "threshold": spec.get("threshold"),
            "validation_f1": spec.get("f1"),
            "validation_precision": spec.get("precision"),
            "validation_recall": spec.get("recall"),
            "criterion": spec.get("criterion"),
        }
        for name, spec in selected_thresholds.items()
    ]
    lines.append(pd.DataFrame(thresh_rows).to_string(index=False))
    lines.extend(
        [
            "",
            "## Threshold-independent validation metrics",
            "",
            "PR-AUC is `average_precision`. ROC-AUC and Brier do not use a cutoff.",
            "",
            independent[independent["split"] == "validation"].to_string(index=False)
            if not independent.empty
            else "_No validation rows._",
            "",
            "## Threshold-dependent metrics (0.50 and validation max-F1)",
            "",
            dependent.to_string(index=False) if not dependent.empty else "_No rows._",
            "",
            "## Confusion matrices",
            "",
            "Columns `tn`, `fp`, `fn`, `tp` in the threshold-dependent table are the",
            "confusion-matrix cells at each threshold.",
            "",
            "## Selected hyperparameters",
            "",
            "Baseline hyperparameters are those in `config/model.yaml` unless",
            "`scripts/08_train_models.py --tune` was used. Tuning, if run, records",
            "the selected grid point and the validation average precision in",
            "`models/metadata/training_metadata.json`. Do not tune on the test set.",
            "",
            "## Limitations",
            "",
            "- We used the same 2021-2022 validation data to choose each model's threshold and evaluate it, so the threshold-based results may be optimistic. We will check final test performance after the team agrees on the model and threshold.",
            "- The positive class is rare; a model can obtain high accuracy by predicting all negatives.",
            "- `class_weight='balanced'` changes the loss, not the sampling design.",
            "- Spatial clustering of fires can inflate apparent skill if townships are treated as independent.",
            "- Weather is nearest Daymet cell at the centroid, not a township-wide field.",
            "- Thresholds chosen on 2021–2022 may not remain optimal in 2023–2025; that check is a later test-set stage.",
            "",
        ]
    )
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest

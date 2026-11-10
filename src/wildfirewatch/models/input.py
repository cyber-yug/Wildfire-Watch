from __future__ import annotations

from pathlib import Path

import pandas as pd

from wildfirewatch.utils.paths import model_config, project_config, resolve_path

FORBIDDEN_FEATURE_COLUMNS = frozenset(
    {
        "TRM",
        "date",
        "year",
        "week",
        "split",
        "report_date",
        "n_reports_next_day",
        "reported_next_day",
    }
)

REQUIRED_IDENTITY_COLUMNS = ("TRM", "date", "year", "split")

CLASS_WEIGHT_NOTE = (
    "class_weight='balanced' reweights the training loss toward the rare positive "
    "class. The resulting predict_proba values are not calibrated probabilities and "
    "must not be treated as empirical frequencies. Inspect Brier score and "
    "reliability diagrams before any probability-style interpretation."
)

TEST_SET_POLICY = (
    "The test split (2023–2025) is reserved. It is not used for fitting, scaling, "
    "seasonal-prior rates, hyperparameter search, threshold selection, or model "
    "choice. Final test scoring requires scripts/09_evaluate_models.py --evaluate-test."
)


def default_dataset_path() -> Path:
    cfg = model_config()
    rel = cfg.get("dataset", "data/processed/ml/township_day_dataset.parquet")
    return resolve_path(rel)


def default_feature_list_path() -> Path:
    cfg = model_config()
    rel = cfg.get("feature_list", "data/processed/ml/feature_columns.csv")
    return resolve_path(rel)


def load_approved_features(path: Path | None = None) -> list[str]:
    path = Path(path) if path is not None else default_feature_list_path()
    if not path.is_file():
        raise FileNotFoundError(f"Approved feature list not found: {path}")
    table = pd.read_csv(path)
    if "feature" not in table.columns:
        raise ValueError(f"{path} must contain a 'feature' column")
    features = [str(name) for name in table["feature"].tolist() if str(name).strip()]
    if not features:
        raise ValueError(f"{path} listed no features")
    leaked = sorted(set(features) & FORBIDDEN_FEATURE_COLUMNS)
    if leaked:
        raise ValueError(f"Approved feature list includes forbidden columns: {leaked}")
    return features


def load_modeling_dataset(path: Path | None = None) -> pd.DataFrame:
    path = Path(path) if path is not None else default_dataset_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Modeling dataset not found: {path}. Build it with scripts/07_build_township_day_dataset.py"
        )
    if path.suffix.lower() != ".parquet":
        raise ValueError(f"Expected a Parquet dataset, got {path}")
    frame = pd.read_parquet(path)
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"])
    return frame


def modeling_target_name() -> str:
    return str(model_config()["target"])


def validate_modeling_frame(
    frame: pd.DataFrame,
    features: list[str],
    *,
    target: str | None = None,
) -> None:
    target = target or modeling_target_name()
    missing_id = [col for col in REQUIRED_IDENTITY_COLUMNS if col not in frame.columns]
    if missing_id:
        raise ValueError(f"Modeling dataset is missing identity columns: {missing_id}")
    if target not in frame.columns:
        raise ValueError(f"Modeling dataset is missing target {target!r}")
    missing_features = [col for col in features if col not in frame.columns]
    if missing_features:
        raise ValueError(f"Approved features missing from dataset: {missing_features}")
    leaked = [col for col in features if col in FORBIDDEN_FEATURE_COLUMNS or col == target]
    if leaked:
        raise ValueError(f"Feature list leaks metadata or the target: {leaked}")
    if not pd.api.types.is_numeric_dtype(frame[target]) and frame[target].dtype != bool:
        raise TypeError(f"Target {target!r} must be numeric or boolean, got {frame[target].dtype}")
    if frame[target].isna().any():
        raise ValueError(f"Target {target!r} contains missing values")
    feature_frame = frame.loc[:, features]
    non_numeric = [
        col
        for col in features
        if not pd.api.types.is_numeric_dtype(feature_frame[col])
    ]
    if non_numeric:
        raise TypeError(f"Non-numeric feature columns: {non_numeric}")
    n_missing = int(feature_frame.isna().sum().sum())
    if n_missing:
        raise ValueError(f"Feature columns contain {n_missing} missing values")


def split_counts(frame: pd.DataFrame, *, target: str | None = None) -> pd.DataFrame:
    target = target or modeling_target_name()
    rows = []
    for name, part in frame.groupby("split", sort=False):
        n_pos = int(part[target].sum())
        rows.append(
            {
                "split": name,
                "n_rows": int(len(part)),
                "n_positive": n_pos,
                "n_negative": int(len(part) - n_pos),
                "positive_rate": float(part[target].mean()) if len(part) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def expected_split_counts() -> dict[str, dict[str, int]]:
    cfg = model_config().get("split", {}).get("expected") or {}
    return {
        name: {"n_rows": int(spec["n_rows"]), "n_positive": int(spec["n_positive"])}
        for name, spec in cfg.items()
    }


def assert_split_counts(
    frame: pd.DataFrame,
    *,
    target: str | None = None,
    expected: dict[str, dict[str, int]] | None = None,
) -> pd.DataFrame:
    counts = split_counts(frame, target=target)
    expected = expected if expected is not None else expected_split_counts()
    if not expected:
        return counts
    observed = counts.set_index("split")
    errors: list[str] = []
    for split_name, spec in expected.items():
        if split_name not in observed.index:
            errors.append(f"missing split {split_name!r}")
            continue
        for key, want in spec.items():
            got = int(observed.loc[split_name, key])
            if got != int(want):
                errors.append(f"{split_name} {key}: expected {want}, got {got}")
    if errors:
        raise AssertionError("Temporal split counts do not match the validated dataset: " + "; ".join(errors))
    return counts


def project_seed() -> int:
    return int(project_config()["random_seed"])

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfirewatch.models.input import load_modeling_dataset
from wildfirewatch.models.training import train_all_models
from wildfirewatch.utils.logging import get_logger

logger = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit WildfireWatch models on the training period only (2006–2020)."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing joblib artifacts in models/trained/.",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help=(
            "Select hyperparameters on the 2021–2022 validation period using the "
            "small grid in config/model.yaml. Does not use the test set."
        ),
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    dataset = load_modeling_dataset()
    result = train_all_models(dataset, overwrite=args.overwrite, tune=args.tune)
    logger.info("Trained models: %s", list(result["models"]))
    logger.info("Seed=%s; test set was not used", result["seed"])


if __name__ == "__main__":
    main()

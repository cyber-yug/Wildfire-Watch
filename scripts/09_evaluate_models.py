from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfirewatch.evaluation.comparison import compare_models
from wildfirewatch.models.input import load_modeling_dataset
from wildfirewatch.utils.logging import get_logger

logger = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Score trained models. Default uses train + validation only. "
            "Pass --evaluate-test only for the final hold-out after model selection."
        )
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        default=False,
        help="Also score the reserved 2023–2025 test set. Does not change fitted models or thresholds.",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    dataset = load_modeling_dataset()
    table = compare_models(dataset, evaluate_test=args.evaluate_test)
    if not args.evaluate_test:
        table = table[table["split"] != "test"]
        logger.info("Test evaluation skipped (pass --evaluate-test for the reserved hold-out).")
    logger.info("\n%s", table.to_string(index=False))


if __name__ == "__main__":
    main()

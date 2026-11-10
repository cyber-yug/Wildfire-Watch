from __future__ import annotations

from typing import Any

from wildfirewatch.evaluation.metrics import classification_metrics
from wildfirewatch.evaluation.validation import temporal_split

__all__ = ["classification_metrics", "compare_models", "temporal_split"]


def __getattr__(name: str) -> Any:
    if name == "compare_models":
        from wildfirewatch.evaluation.comparison import compare_models

        return compare_models
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

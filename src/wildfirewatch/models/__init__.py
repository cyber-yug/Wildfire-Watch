from __future__ import annotations

from typing import Any

__all__ = ["train_all_models"]


def __getattr__(name: str) -> Any:
    if name == "train_all_models":
        from wildfirewatch.models.training import train_all_models

        return train_all_models
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

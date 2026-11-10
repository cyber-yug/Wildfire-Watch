from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_CONFIG_MARKER = "config/project.yaml"


def project_root() -> Path:
    """Return the repository root (directory that contains config/project.yaml)."""
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / _CONFIG_MARKER).exists():
            return candidate
    raise FileNotFoundError(f"Could not locate {_CONFIG_MARKER} from {here}")


def load_yaml(relative_path: str | Path) -> dict[str, Any]:
    path = project_root() / relative_path
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}")
    return data


def project_config() -> dict[str, Any]:
    return load_yaml("config/project.yaml")


def data_config() -> dict[str, Any]:
    return load_yaml("config/data.yaml")


def model_config() -> dict[str, Any]:
    return load_yaml("config/model.yaml")


def resolve_path(relative: str | Path) -> Path:
    path = Path(relative)
    if path.is_absolute():
        return path
    return project_root() / path


def to_project_relative(path: str | Path, extra_root: Path | None = None) -> str:
    """Return a portable POSIX path relative to the repo (or extra_root)."""
    resolved = Path(path).resolve()
    candidates: list[Path] = [project_root().resolve()]
    if extra_root is not None:
        candidates.append(Path(extra_root).resolve())
    for root in candidates:
        try:
            return resolved.relative_to(root).as_posix()
        except ValueError:
            continue
    return resolved.as_posix()

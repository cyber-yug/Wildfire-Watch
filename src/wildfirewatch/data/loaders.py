from __future__ import annotations

from pathlib import Path

import pandas as pd

from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import data_config, project_config, resolve_path

logger = get_logger(__name__)


def load_wildfire_csv(path: str | Path | None = None) -> pd.DataFrame:
    cfg = data_config()["wildfire"]
    project = project_config()
    if path is None:
        path = resolve_path(project["paths"]["raw_wildfire"]) / cfg["filename"]
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Wildfire CSV not found at {path}. "
            "Download the Alberta historical wildfire file into data/raw/wildfire/."
        )
    logger.info("Loading wildfire records from %s", path)
    return pd.read_csv(path, encoding=cfg.get("encoding", "utf-8"), low_memory=False)

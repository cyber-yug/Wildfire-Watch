from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from wildfirewatch.utils.paths import project_config, resolve_path


def plot_fires_by_year(fires: pd.DataFrame, dest: Path | None = None) -> Path:
    counts = fires.groupby("fire_year").size()
    fig, ax = plt.subplots(figsize=(8, 4))
    counts.plot(kind="bar", ax=ax, color="#c0392b")
    ax.set_xlabel("Year")
    ax.set_ylabel("Ignitions")
    ax.set_title("Historical wildfire records by year")
    dest = dest or resolve_path(project_config()["paths"]["outputs"]) / "figures" / "fires_by_year.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return dest

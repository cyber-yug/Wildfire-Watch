from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd

from wildfirewatch.utils.paths import project_config, resolve_path


def plot_township_fire_counts(
    townships: gpd.GeoDataFrame,
    summary: pd.DataFrame,
    study_ids: pd.Series | None = None,
    dest: Path | None = None,
) -> Path:
    merged = townships.merge(summary[["TRM", "n_fires"]], on="TRM", how="left")
    merged["n_fires"] = merged["n_fires"].fillna(0)
    fig, ax = plt.subplots(figsize=(8, 10))
    merged.plot(column="n_fires", cmap="YlOrRd", legend=True, ax=ax, linewidth=0.05)
    if study_ids is not None:
        merged[merged["TRM"].isin(study_ids.astype("string"))].boundary.plot(
            ax=ax, color="navy", linewidth=0.4
        )
    ax.set_axis_off()
    ax.set_title("Wildfire counts by Alberta township")
    dest = dest or resolve_path(project_config()["paths"]["outputs"]) / "maps" / "township_fire_counts.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return dest


def plot_selected_study_area(
    townships: gpd.GeoDataFrame,
    selected_ids: pd.Series,
    dest: Path | None = None,
    title: str = "Approved study area",
) -> Path:
    """Map the approved study townships in red over the provincial grid."""
    ids = selected_ids.astype("string")
    fig, ax = plt.subplots(figsize=(8, 10))
    townships.boundary.plot(ax=ax, color="#dddddd", linewidth=0.05)
    selected = townships[townships["TRM"].astype("string").isin(ids)]
    selected.plot(ax=ax, color="#c0392b", edgecolor="#6b1d14", linewidth=0.2, alpha=0.85)
    ax.set_axis_off()
    ax.set_title(title)
    dest = dest or resolve_path(project_config()["paths"]["outputs"]) / "maps" / "study_area_final.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return dest

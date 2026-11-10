from __future__ import annotations

import geopandas as gpd
import pandas as pd

from wildfirewatch.spatial.township import load_townships
from wildfirewatch.utils.identifiers import normalize_trm
from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import project_config

logger = get_logger(__name__)


def assign_townships(
    fires: pd.DataFrame,
    townships: gpd.GeoDataFrame | None = None,
) -> gpd.GeoDataFrame:
    """Point-in-polygon join of fire locations to official ATS polygons.

    Unmatched records are preserved with null ``TRM``. They are not assigned to
    the nearest township.
    """
    if townships is None:
        townships = load_townships()
    geographic = project_config()["crs"]["geographic"]
    projected = project_config()["crs"]["projected"]

    fire_gdf = gpd.GeoDataFrame(
        fires.copy(),
        geometry=gpd.points_from_xy(fires["longitude"], fires["latitude"]),
        crs=geographic,
    )
    fire_gdf = fire_gdf.to_crs(projected)
    township_proj = townships.to_crs(projected)[
        ["TRM", "M", "RGE", "TWP", "DESCRIPTOR", "geometry"]
    ].copy()
    township_proj["TRM"] = normalize_trm(township_proj["TRM"])

    joined = gpd.sjoin(fire_gdf, township_proj, how="left", predicate="within")
    if "index_right" in joined.columns:
        multi = joined.index.value_counts()
        n_multi = int((multi > 1).sum())
        if n_multi:
            logger.warning(
                "%s fires intersect more than one township polygon; keeping the first match",
                n_multi,
            )
            joined = joined[~joined.index.duplicated(keep="first")]

    joined["TRM"] = normalize_trm(joined["TRM"])
    unmatched = int(joined["TRM"].isna().sum())
    if unmatched:
        logger.warning(
            "%s fires did not fall inside a township polygon; leaving unmatched",
            unmatched,
        )
    return joined

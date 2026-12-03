from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

from wildfirewatch.utils.identifiers import normalize_trm, pad_ats_trm
from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import data_config, project_config, resolve_path

logger = get_logger(__name__)

ATS_MAPSERVER = (
    "https://geospatial.alberta.ca/mimas/rest/services/"
    "wildfire/wildfire_alberta_township_system/MapServer/1/query"
)


def spatial_dir() -> Path:
    return resolve_path(project_config()["paths"]["raw_spatial"])


def load_townships(prefer_gpkg: bool = True) -> gpd.GeoDataFrame:
    cfg = data_config()["spatial"]
    directory = spatial_dir()
    gpkg = directory / cfg["townships_gpkg"]
    geojson = directory / cfg["townships_geojson"]
    if prefer_gpkg and gpkg.exists():
        path = gpkg
        gdf = gpd.read_file(path, layer=cfg.get("townships_layer"))
    elif geojson.exists():
        gdf = gpd.read_file(geojson)
    elif gpkg.exists():
        gdf = gpd.read_file(gpkg, layer=cfg.get("townships_layer"))
    else:
        raise FileNotFoundError(
            f"Township polygons not found in {directory}. "
            "Run download_alberta_townships() first."
        )
    if gdf.crs is None:
        gdf = gdf.set_crs(project_config()["crs"]["geographic"])
    gdf["TRM"] = pad_ats_trm(gdf["TRM"])
    return gdf


def load_township_centroids() -> pd.DataFrame:
    cfg = data_config()["spatial"]
    path = spatial_dir() / cfg["centroids_csv"]
    if not path.exists():
        raise FileNotFoundError(f"Centroid CSV not found: {path}")
    df = pd.read_csv(path, dtype={"TRM": "string"})
    df["TRM"] = pad_ats_trm(df["TRM"])
    return df


def download_alberta_townships(
    batch_size: int = 500,
    pause_seconds: float = 0.2,
) -> gpd.GeoDataFrame:
    """Download ATS township polygons from Alberta's MapServer into data/raw/spatial/."""
    import time

    session = requests.Session()
    ids_payload = session.get(
        ATS_MAPSERVER,
        params={"where": "1=1", "returnIdsOnly": "true", "f": "json"},
        timeout=180,
    )
    ids_payload.raise_for_status()
    object_ids = ids_payload.json().get("objectIds") or []
    if not object_ids:
        raise RuntimeError("No township IDs returned from MapServer.")

    logger.info("Downloading %s township polygons", len(object_ids))
    features: list[dict] = []
    for start in range(0, len(object_ids), batch_size):
        batch = object_ids[start : start + batch_size]
        data = session.get(
            ATS_MAPSERVER,
            params={
                "objectIds": ",".join(map(str, batch)),
                "outFields": "OBJECTID,TRM,M,RGE,TWP,DESCRIPTOR",
                "returnGeometry": "true",
                "outSR": "4326",
                "f": "geojson",
            },
            timeout=180,
        )
        data.raise_for_status()
        features.extend(data.json().get("features", []))
        time.sleep(pause_seconds)

    gdf = gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
    gdf = gdf.dropna(subset=["geometry"])
    gdf["TRM"] = gdf["TRM"].astype("string")
    gdf = gdf.drop_duplicates(subset=["OBJECTID"])
    invalid = ~gdf.geometry.is_valid
    if invalid.any():
        gdf.loc[invalid, "geometry"] = gdf.loc[invalid, "geometry"].make_valid()

    out_dir = spatial_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = data_config()["spatial"]
    gdf.to_file(out_dir / cfg["townships_geojson"], driver="GeoJSON")
    gdf.to_file(
        out_dir / cfg["townships_gpkg"],
        layer=cfg["townships_layer"],
        driver="GPKG",
    )

    projected = gdf.to_crs(project_config()["crs"]["projected"])
    centroids = projected.geometry.centroid
    centroid_gdf = gpd.GeoDataFrame(
        gdf.drop(columns="geometry").copy(),
        geometry=centroids,
        crs=projected.crs,
    ).to_crs(project_config()["crs"]["geographic"])
    centroid_gdf["longitude"] = centroid_gdf.geometry.x
    centroid_gdf["latitude"] = centroid_gdf.geometry.y
    centroid_gdf.drop(columns="geometry").to_csv(
        out_dir / cfg["centroids_csv"], index=False
    )
    logger.info("Wrote township files to %s", out_dir)
    return gdf

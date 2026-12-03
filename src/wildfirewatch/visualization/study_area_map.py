from __future__ import annotations

from pathlib import Path

import folium
import geopandas as gpd
import pandas as pd

from wildfirewatch.utils.paths import project_config, resolve_path

PALETTE = [
    "#1b9e77",
    "#d95f02",
    "#7570b3",
    "#e7298a",
    "#66a61e",
    "#e6ab02",
    "#a6761d",
]


def write_candidate_map(
    regions: dict[str, gpd.GeoDataFrame],
    dest: Path | None = None,
) -> Path:
    """Interactive map of candidate regions. Not a finalized study-area boundary."""
    dest = dest or resolve_path(project_config()["paths"]["outputs"]) / "maps" / "study_area_candidates.html"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not regions:
        raise ValueError("No candidate regions to map.")

    frames = []
    for name, gdf in regions.items():
        piece = gdf.to_crs("EPSG:4326")[["TRM", "geometry"]].copy()
        piece["candidate_id"] = name
        piece["geometry"] = piece.geometry.simplify(0.02, preserve_topology=True)
        frames.append(piece)
    combined = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:4326")
    union = combined.geometry.union_all()
    center = union.centroid
    fmap = folium.Map(location=[center.y, center.x], zoom_start=5, tiles="OpenStreetMap")
    names = list(regions)
    for index, name in enumerate(names):
        color = PALETTE[index % len(PALETTE)]
        subset = combined[combined["candidate_id"] == name]
        folium.GeoJson(
            subset.__geo_interface__,
            name=name,
            style_function=lambda _feature, color=color: {
                "fillColor": color,
                "color": color,
                "weight": 0.6,
                "fillOpacity": 0.35,
            },
            tooltip=folium.GeoJsonTooltip(fields=["TRM", "candidate_id"]),
        ).add_to(fmap)
    folium.LayerControl().add_to(fmap)
    fmap.save(str(dest))
    return dest


def write_final_study_area_map(
    region: gpd.GeoDataFrame,
    dest: Path | None = None,
) -> Path:
    """Interactive map of the approved contiguous study area."""
    dest = dest or resolve_path(project_config()["paths"]["outputs"]) / "maps" / "study_area_final.html"
    dest.parent.mkdir(parents=True, exist_ok=True)
    frame = region.to_crs("EPSG:4326")[["TRM", "geometry"]].copy()
    if "role" in region.columns:
        frame["role"] = region["role"].astype(str).values
    else:
        frame["role"] = "selected"
    frame["geometry"] = frame.geometry.simplify(0.01, preserve_topology=True)
    union = frame.geometry.union_all()
    center = union.centroid
    fmap = folium.Map(location=[center.y, center.x], zoom_start=8, tiles="OpenStreetMap")
    role_colors = {
        "activity": "#c0392b",
        "negative_ring": "#2980b9",
        "interior_zero": "#8e44ad",
        "negative_candidate": "#2980b9",
        "selected": "#c0392b",
    }
    folium.GeoJson(
        frame.__geo_interface__,
        name="Approved study area",
        style_function=lambda feature: {
            "fillColor": role_colors.get(feature["properties"].get("role"), "#c0392b"),
            "color": "#6b1d14",
            "weight": 0.8,
            "fillOpacity": 0.55,
        },
        tooltip=folium.GeoJsonTooltip(fields=["TRM", "role"]),
    ).add_to(fmap)
    folium.LayerControl().add_to(fmap)
    fmap.save(str(dest))
    return dest

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

from pathlib import Path

from wildfirewatch.spatial.study_area import (
    contiguous_activity_clusters,
    expand_cluster,
    queen_component_count,
    train_period_fire_summary,
)


def test_contiguous_clusters_are_diagnostic_not_final():
    townships = gpd.GeoDataFrame(
        {
            "TRM": ["A", "B", "C"],
            "geometry": [
                box(0, 0, 1, 1),
                box(1, 0, 2, 1),
                box(10, 10, 11, 11),
            ],
        },
        crs="EPSG:4326",
    )
    summary = pd.DataFrame({"TRM": ["A", "C"], "n_fires": [8, 8]})
    result = contiguous_activity_clusters(townships, summary, min_fires=5)
    roles = result.set_index("TRM")["role"]
    assert roles["A"] == "activity"
    assert roles["C"] == "activity"
    assert roles["B"] == "negative_candidate"
    assert result.loc[result["TRM"] == "A", "cluster_id"].iloc[0] != result.loc[
        result["TRM"] == "C", "cluster_id"
    ].iloc[0]


def test_numeric_trm_join_preserves_leading_zeros():
    townships = gpd.GeoDataFrame(
        {
            "TRM": ["068104", "069104"],
            "geometry": [box(0, 0, 1, 1), box(1, 0, 2, 1)],
        },
        crs="EPSG:4326",
    )
    summary = pd.DataFrame({"TRM": [68104], "n_fires": [9]})
    result = contiguous_activity_clusters(townships, summary, min_fires=5)
    roles = result.set_index("TRM")["role"]
    assert roles["068104"] == "activity"
    assert roles["069104"] == "negative_candidate"


def test_train_period_summary_excludes_test_years():
    fires = pd.DataFrame(
        {
            "TRM": ["068104", "068104", "068104"],
            "fire_id": ["a", "b", "c"],
            "fire_year": [2010, 2020, 2024],
            "event_date": pd.to_datetime(["2010-06-01", "2020-06-01", "2024-06-01"]),
            "latitude": [55.0, 55.0, 55.0],
            "longitude": [-115.0, -115.0, -115.0],
        }
    )
    summary = train_period_fire_summary(fires)
    assert int(summary.loc[summary["TRM"] == "068104", "n_fires"].iloc[0]) == 2


def test_queen_component_count_separates_islands():
    townships = gpd.GeoDataFrame(
        {
            "TRM": ["A", "B", "C"],
            "geometry": [
                box(-115.2, 51.0, -115.1, 51.1),
                box(-115.1, 51.0, -115.0, 51.1),
                box(-114.0, 52.0, -113.9, 52.1),
            ],
        },
        crs="EPSG:4326",
    )
    assert queen_component_count(townships.iloc[:2]) == 1
    assert queen_component_count(townships) == 2


def test_expand_cluster_keeps_zero_fire_neighbors():
    townships = gpd.GeoDataFrame(
        {
            "TRM": ["A", "B"],
            "geometry": [box(0, 0, 1, 1), box(1, 0, 2, 1)],
        },
        crs="EPSG:4326",
    )
    region = expand_cluster(townships, ["A"])
    assert set(region["TRM"]) == {"A", "B"}
    assert region.set_index("TRM").loc["B", "role"] == "negative_ring"


def test_final_study_area_csv_has_76_unique_trms():
    path = Path("data/processed/spatial/final_study_area_townships.csv")
    assert path.exists()
    frame = pd.read_csv(path, dtype={"TRM": "string"})
    assert len(frame) == 76
    assert frame["TRM"].nunique() == 76
    assert frame["candidate_id"].eq("train_mf10_rank1_expanded").all()
    assert int(frame["in_study_area"].sum()) == 76

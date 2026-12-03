import geopandas as gpd
import pandas as pd
from shapely.geometry import box

from wildfirewatch.spatial.spatial_join import assign_townships
from wildfirewatch.utils.identifiers import normalize_trm, pad_ats_trm, valid_trm_mask


def _townships() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "TRM": ["001"],
            "M": [4],
            "RGE": [1],
            "TWP": [1],
            "DESCRIPTOR": ["TWP-001"],
            "geometry": [box(-116, 54, -114, 56)],
        },
        crs="EPSG:4326",
    )


def test_assign_townships_within_polygon():
    fires = pd.DataFrame(
        {
            "fire_id": ["F1"],
            "latitude": [55.0],
            "longitude": [-115.0],
        }
    )
    joined = assign_townships(fires, townships=_townships())
    assert joined.iloc[0]["TRM"] == "001"


def test_unmatched_fires_are_not_snapped_to_nearest():
    fires = pd.DataFrame(
        {
            "fire_id": ["F2"],
            "latitude": [49.5],
            "longitude": [-110.5],
        }
    )
    joined = assign_townships(fires, townships=_townships())
    assert pd.isna(joined.iloc[0]["TRM"])


def test_centroid_trm_recovers_leading_zeros():
    restored = pad_ats_trm(pd.Series(["68104", "001014", "A", "84215.0"]))
    assert restored.tolist() == ["068104", "001014", "A", "084215"]


def test_invalid_township_identifiers_are_treated_as_missing():
    values = pd.Series(["001", " ", None, "nan"])
    normalized = normalize_trm(values)
    assert normalized.tolist()[0] == "001"
    assert valid_trm_mask(normalized).tolist() == [True, False, False, False]

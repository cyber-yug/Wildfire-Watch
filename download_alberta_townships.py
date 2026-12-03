
import time
import requests
import geopandas as gpd
import pandas as pd

BASE_URL = (
    "https://geospatial.alberta.ca/mimas/rest/services/"
    "wildfire/wildfire_alberta_township_system/MapServer/1"
)

QUERY_URL = f"{BASE_URL}/query"

OUTPUT_GEOJSON = "alberta_townships.geojson"
OUTPUT_GPKG = "alberta_townships.gpkg"
OUTPUT_CSV = "alberta_township_centroids.csv"

BATCH_SIZE = 500

session = requests.Session()


def get_json(params):
    response = session.get(
        QUERY_URL,
        params=params,
        timeout=180
    )
    response.raise_for_status()

    data = response.json()

    if "error" in data:
        raise RuntimeError(data["error"])

    return data



# 1. Get all township feature IDs


print("Retrieving township IDs...")

result = get_json({
    "where": "1=1",
    "returnIdsOnly": "true",
    "f": "json"
})

object_ids = result.get("objectIds", [])

if not object_ids:
    raise RuntimeError("No township IDs returned.")

print("Total township IDs:", len(object_ids))



# 2. Download township polygons in batches


all_features = []

for start in range(0, len(object_ids), BATCH_SIZE):

    batch = object_ids[start:start + BATCH_SIZE]

    print(
        f"Downloading {start + 1} to "
        f"{start + len(batch)} of {len(object_ids)}"
    )

    data = get_json({
        "objectIds": ",".join(map(str, batch)),
        "outFields": "OBJECTID,TRM,M,RGE,TWP,DESCRIPTOR",
        "returnGeometry": "true",
        "outSR": "4326",
        "f": "geojson"
    })

    features = data.get("features", [])

    if len(features) != len(batch):
        raise RuntimeError(
            f"Expected {len(batch)} features, "
            f"received {len(features)}"
        )

    all_features.extend(features)

    time.sleep(0.2)



# 3. Create GeoDataFrame


print("Creating GeoDataFrame...")

gdf = gpd.GeoDataFrame.from_features(
    all_features,
    crs="EPSG:4326"
)

gdf = gdf.dropna(subset=["geometry"])

# Preserve township identifiers as strings.
gdf["TRM"] = gdf["TRM"].astype("string")

# Remove duplicate feature IDs, if any.
gdf = gdf.drop_duplicates(subset=["OBJECTID"])

print("Downloaded features:", len(gdf))
print("Columns:", gdf.columns.tolist())



# 4. Check geometry quality


print("Invalid geometries:", (~gdf.geometry.is_valid).sum())

if (~gdf.geometry.is_valid).any():
    gdf.loc[~gdf.geometry.is_valid, "geometry"] = (
        gdf.loc[~gdf.geometry.is_valid, "geometry"].make_valid()
    )

print("Remaining invalid geometries:",
      (~gdf.geometry.is_valid).sum())



# 5. Save complete township polygons


gdf.to_file(
    OUTPUT_GEOJSON,
    driver="GeoJSON"
)

gdf.to_file(
    OUTPUT_GPKG,
    layer="alberta_townships",
    driver="GPKG"
)



# 6. Calculate accurate township centroids


# Project to Alberta 10TM before calculating centroids.
projected = gdf.to_crs("EPSG:3400")

centroids = projected.geometry.centroid

centroid_gdf = gpd.GeoDataFrame(
    gdf.drop(columns="geometry").copy(),
    geometry=centroids,
    crs="EPSG:3400"
).to_crs("EPSG:4326")

centroid_gdf["longitude"] = centroid_gdf.geometry.x
centroid_gdf["latitude"] = centroid_gdf.geometry.y

centroid_gdf.drop(columns="geometry").to_csv(
    OUTPUT_CSV,
    index=False
)

print("\nDownload completed!")
print("Township count:", len(gdf))
print("GeoJSON:", OUTPUT_GEOJSON)
print("GeoPackage:", OUTPUT_GPKG)
print("Centroid CSV:", OUTPUT_CSV)

print("\nSample township records:")
print(
    centroid_gdf[
        ["OBJECTID", "TRM", "M", "RGE", "TWP",
         "latitude", "longitude"]
    ].head(10)
)

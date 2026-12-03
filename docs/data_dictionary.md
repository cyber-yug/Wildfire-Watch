# Data dictionary

## Alberta historical wildfires

Source: Government of Alberta historical wildfire open data
(`fp-historical-wildfire-data-2006-2025.csv`).

| Field | Role |
| --- | --- |
| FIRE_NUMBER | Unique incident identifier |
| YEAR | Calendar year of the fire |
| LATITUDE / LONGITUDE | Discovery location (WGS84) |
| REPORTED_DATE | Event date for labels (newly reported wildfire) |
| DISCOVERED_DATE / FIRE_START_DATE | Audit-only timestamps; never used as label substitutes |
| CURRENT_SIZE / SIZE_CLASS | Final reported size |
| GENERAL_CAUSE | Cause grouping |
| FIRE_TYPE | Surface / crown / etc. |

## Alberta Township System

Polygons and centroids from the Alberta wildfire ATS MapServer.

| Field | Role |
| --- | --- |
| TRM | Township identifier used as the spatial unit |
| M / RGE / TWP | Meridian, range, township |
| DESCRIPTOR | Human-readable ATS label |
| longitude / latitude | Polygon centroid in EPSG:4326 |

## Daymet daily weather

NASA ORNL Daymet V4 R1 nearest 1 km grid cell at township centroids
(not a polygon average). Catalog coverage through 2025 (checked 2026-11-06).

| Variable | Description |
| --- | --- |
| tmax, tmin | Daily max/min temperature (°C) |
| prcp | Daily precipitation (mm) |
| srad | Shortwave radiation (W/m²) |
| vp | Vapour pressure (Pa) |
| dayl | Day length (s) |
| tavg | Mean of tmax and tmin |

Lag and rolling columns (`*_lag1`, `*_roll7`, …) are computed from **previous**
days only.

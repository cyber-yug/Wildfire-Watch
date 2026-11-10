from __future__ import annotations

from collections import Counter

import pandas as pd

from wildfirewatch.utils.identifiers import pad_ats_trm, valid_trm_mask
from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import data_config, model_config, project_config

logger = get_logger(__name__)


def township_summary(assigned: pd.DataFrame) -> pd.DataFrame:
    """Per-township fire counts for assigned records only."""
    assigned = assigned.copy()
    assigned["TRM"] = pad_ats_trm(assigned["TRM"])
    if "event_date" in assigned.columns:
        assigned["event_date"] = pd.to_datetime(assigned["event_date"], errors="coerce")
        assigned["year"] = assigned["event_date"].dt.year
    valid = assigned[valid_trm_mask(assigned["TRM"])]
    summary = (
        valid.groupby("TRM", dropna=False)
        .agg(
            n_fires=("fire_id", "count"),
            first_year=("fire_year", "min"),
            last_year=("fire_year", "max"),
            mean_lat=("latitude", "mean"),
            mean_lon=("longitude", "mean"),
        )
        .reset_index()
        .sort_values("n_fires", ascending=False)
    )
    return summary


def select_study_townships(summary: pd.DataFrame) -> pd.DataFrame:
    """Legacy count-based shortlist. Not a final study-area definition."""
    cfg = data_config()["study_area"]
    logger.warning(
        "select_study_townships() is a count-based diagnostic only; "
        "it does not finalize the study region."
    )
    selected = summary[summary["n_fires"] >= cfg["min_fires"]].copy()
    if "top_n_townships" in cfg:
        selected = selected.head(int(cfg["top_n_townships"]))
    selected["in_study_area"] = False
    selected["selection_status"] = "count_based_diagnostic"
    return selected.reset_index(drop=True)


def selection_end_year() -> int:
    """Last year allowed when defining clusters (training era; excludes test)."""
    return int(model_config()["split"]["train_end_year"])


def _union_find_components(nodes: list[str], edges: list[tuple[str, str]]) -> dict[str, int]:
    parent = {node: node for node in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for left, right in edges:
        if left in parent and right in parent:
            union(left, right)

    root_to_id: dict[str, int] = {}
    labels: dict[str, int] = {}
    next_id = 0
    for node in nodes:
        root = find(node)
        if root not in root_to_id:
            root_to_id[root] = next_id
            next_id += 1
        labels[node] = root_to_id[root]
    return labels


def queen_component_count(polygons) -> int:
    """Number of queen-adjacent connected components among township polygons."""
    import geopandas as gpd

    frame: gpd.GeoDataFrame = polygons.copy()
    frame["TRM"] = pad_ats_trm(frame["TRM"])
    ids = frame["TRM"].astype(str).tolist()
    if len(ids) <= 1:
        return len(ids)
    projected = frame.to_crs(project_config()["crs"]["projected"])
    touches = gpd.sjoin(
        projected[["TRM", "geometry"]],
        projected[["TRM", "geometry"]],
        how="inner",
        predicate="intersects",
    )
    touches = touches[touches["TRM_left"] != touches["TRM_right"]]
    edges = list(
        zip(touches["TRM_left"].astype(str), touches["TRM_right"].astype(str), strict=False)
    )
    labels = _union_find_components(ids, edges)
    return len(set(labels.values()))


def fire_season_day_count(start_year: int, end_year: int) -> int:
    season = project_config()["fire_season"]
    days = pd.date_range(f"{start_year}-01-01", f"{end_year}-12-31", freq="D")
    return int(days.month.isin(range(season["start_month"], season["end_month"] + 1)).sum())


def _filled_union(geoms):
    from shapely.geometry import MultiPolygon, Polygon
    from shapely.ops import unary_union

    union = unary_union(list(geoms))
    if union.is_empty:
        return union
    if union.geom_type == "Polygon":
        return Polygon(union.exterior)
    if union.geom_type == "MultiPolygon":
        return unary_union([Polygon(part.exterior) for part in union.geoms])
    return union


def contiguous_activity_clusters(
    townships,
    summary: pd.DataFrame,
    min_fires: int | None = None,
):
    """Label spatially contiguous clusters of townships that meet ``min_fires``.

    Adjacent zero-fire townships that touch a cluster are attached as
    ``negative_candidate``. This does not choose the study area.
    """
    import geopandas as gpd

    cfg = data_config()["study_area"]
    min_fires = int(min_fires if min_fires is not None else cfg["min_fires"])
    polygons: gpd.GeoDataFrame = townships.copy()
    polygons["TRM"] = pad_ats_trm(polygons["TRM"])
    stats = summary.copy()
    stats["TRM"] = pad_ats_trm(stats["TRM"])
    merged = polygons.merge(stats[["TRM", "n_fires"]], on="TRM", how="left")
    merged["n_fires"] = merged["n_fires"].fillna(0).astype(int)
    active = merged[merged["n_fires"] >= min_fires]
    if active.empty:
        merged["cluster_id"] = pd.NA
        merged["role"] = "excluded"
        return merged.drop(columns="geometry", errors="ignore")

    projected = project_config()["crs"]["projected"]
    active_proj = active.to_crs(projected)
    touches = gpd.sjoin(
        active_proj[["TRM", "geometry"]],
        active_proj[["TRM", "geometry"]],
        how="inner",
        predicate="intersects",
    )
    touches = touches[touches["TRM_left"] != touches["TRM_right"]]
    edges = list(
        zip(
            touches["TRM_left"].astype(str),
            touches["TRM_right"].astype(str),
            strict=False,
        )
    )
    labels = _union_find_components(active["TRM"].astype(str).tolist(), edges)
    merged["cluster_id"] = merged["TRM"].astype(str).map(labels)
    merged["role"] = "excluded"
    merged.loc[merged["cluster_id"].notna(), "role"] = "activity"

    inactive = merged.loc[merged["role"].eq("excluded")]
    neighbors = gpd.sjoin(
        inactive.to_crs(projected)[["TRM", "geometry"]],
        active_proj[["TRM", "geometry"]],
        how="inner",
        predicate="intersects",
    )
    if not neighbors.empty:
        neighbor_ids = set(neighbors["TRM_left"].astype(str))
        cluster_lookup = neighbors.groupby("TRM_left")["TRM_right"].agg(
            lambda s: labels.get(str(s.iloc[0]))
        )
        mask = merged["TRM"].astype(str).isin(neighbor_ids)
        merged.loc[mask, "role"] = "negative_candidate"
        merged.loc[mask, "cluster_id"] = merged.loc[mask, "TRM"].astype(str).map(cluster_lookup)

    logger.info(
        "Contiguous cluster diagnostic: %s activity townships, %s negative candidates, %s clusters",
        int((merged["role"] == "activity").sum()),
        int((merged["role"] == "negative_candidate").sum()),
        merged["cluster_id"].nunique(dropna=True),
    )
    return merged.drop(columns="geometry", errors="ignore")


def train_period_fire_summary(fires: pd.DataFrame) -> pd.DataFrame:
    """Township fire counts using only the training years (no test-period labels)."""
    frame = fires.copy()
    frame["TRM"] = pad_ats_trm(frame["TRM"])
    frame = frame[valid_trm_mask(frame["TRM"])]
    frame["event_date"] = pd.to_datetime(frame["event_date"], errors="coerce")
    years = project_config()["years"]
    end = selection_end_year()
    frame = frame[
        frame["event_date"].dt.year.between(years["start"], end)
        & frame["event_date"].notna()
    ]
    return township_summary(frame)


def expand_cluster(
    townships,
    activity_ids: list[str],
    include_touching_negatives: bool = True,
    fill_holes: bool = True,
):
    """Return townships in a contiguous region: activity + optional ring + holes.

    Zero-fire townships are kept when they touch or sit inside the cluster.
    They are never dropped silently.
    """
    import geopandas as gpd

    polygons: gpd.GeoDataFrame = townships.copy()
    polygons["TRM"] = pad_ats_trm(polygons["TRM"])
    activity_ids = [str(i) for i in activity_ids]
    roles = {trm: "excluded" for trm in polygons["TRM"].astype(str)}
    for trm in activity_ids:
        roles[trm] = "activity"
    projected = polygons.to_crs(project_config()["crs"]["projected"])
    active = projected[projected["TRM"].astype(str).isin(activity_ids)]
    if include_touching_negatives and not active.empty:
        others = projected[~projected["TRM"].astype(str).isin(activity_ids)]
        neighbors = gpd.sjoin(
            others[["TRM", "geometry"]],
            active[["TRM", "geometry"]],
            how="inner",
            predicate="intersects",
        )
        for trm in neighbors["TRM_left"].astype(str).unique():
            if roles.get(trm) == "excluded":
                roles[trm] = "negative_ring"
    if fill_holes and not active.empty:
        filled = _filled_union(active.geometry)
        if filled and not filled.is_empty:
            pts = projected.copy()
            pts["geometry"] = pts.representative_point()
            inside = pts[pts.geometry.within(filled)]
            for trm in inside["TRM"].astype(str):
                if roles.get(trm) == "excluded":
                    roles[trm] = "interior_zero"
    keep = [trm for trm, role in roles.items() if role != "excluded"]
    out = polygons[polygons["TRM"].astype(str).isin(keep)].copy()
    out["role"] = out["TRM"].astype(str).map(roles)
    return out


def enumerate_activity_components(townships, train_summary: pd.DataFrame, min_fires: int):
    """Connected components of townships with train-period fires >= min_fires."""
    labeled = contiguous_activity_clusters(townships, train_summary, min_fires=min_fires)
    labeled = labeled[labeled["role"] == "activity"].copy()
    if labeled.empty:
        return []
    components = []
    for cluster_id, group in labeled.groupby("cluster_id"):
        components.append(
            {
                "min_fires": min_fires,
                "component_id": int(cluster_id),
                "n_activity": len(group),
                "activity_ids": group["TRM"].astype(str).tolist(),
            }
        )
    components.sort(key=lambda item: item["n_activity"], reverse=True)
    return components


def evaluate_region(
    name: str,
    region,
    fires: pd.DataFrame,
    train_summary: pd.DataFrame,
    *,
    min_fires: int,
    component_rank: int,
    isolated: bool,
) -> dict:
    """Compute selection-era and full-history diagnostics for one contiguous region."""
    season = project_config()["fire_season"]
    years_cfg = project_config()["years"]
    train_end = selection_end_year()
    ids = set(region["TRM"].astype(str))
    train_lookup = train_summary.set_index("TRM")["n_fires"] if len(train_summary) else pd.Series(dtype=int)

    def _stats(frame: pd.DataFrame, start: int, end: int) -> dict:
        subset = frame.copy()
        subset["TRM"] = pad_ats_trm(subset["TRM"])
        subset = subset[subset["TRM"].astype(str).isin(ids)]
        subset["event_date"] = pd.to_datetime(subset["event_date"], errors="coerce").dt.normalize()
        subset = subset[subset["event_date"].notna()]
        subset = subset[subset["event_date"].dt.year.between(start, end)]
        in_season = subset["event_date"].dt.month.between(season["start_month"], season["end_month"])
        report_dates = subset.loc[in_season, ["TRM", "event_date"]].drop_duplicates()
        n_days = fire_season_day_count(start, end)
        n_township_days = len(ids) * n_days
        year_counts = Counter(subset["event_date"].dt.year.astype(int))
        month_counts = Counter(subset["event_date"].dt.month.astype(int))
        year_str = ";".join(f"{year}:{year_counts[year]}" for year in range(start, end + 1))
        month_str = ";".join(
            f"{month}:{month_counts.get(month, 0)}" for month in range(1, 13)
        )
        positives = len(report_dates)
        return {
            "n_fire_records": int(len(subset)),
            "n_positive_township_dates": positives,
            "n_fire_season_township_days": n_township_days,
            "positive_township_day_rate": (
                positives / n_township_days if n_township_days else float("nan")
            ),
            "year_counts": year_str,
            "month_counts": month_str,
        }

    n_activity = int((region["role"] == "activity").sum()) if "role" in region.columns else len(region)
    n_zero_train = 0
    n_with_train_fire = 0
    for trm in ids:
        n = int(train_lookup.get(trm, 0)) if trm in train_lookup.index else 0
        if n > 0:
            n_with_train_fire += 1
        else:
            n_zero_train += 1

    train_stats = _stats(fires, years_cfg["start"], train_end)
    full_stats = _stats(fires, years_cfg["start"], years_cfg["end"])
    centroid = region.to_crs(project_config()["crs"]["geographic"])
    bounds = centroid.total_bounds
    return {
        "candidate_id": name,
        "min_fires_threshold": min_fires,
        "component_rank": component_rank,
        "isolated_or_low_activity": isolated,
        "n_townships": len(ids),
        "n_activity_townships": n_activity,
        "n_townships_with_train_fires": n_with_train_fire,
        "n_townships_zero_train_fires": n_zero_train,
        "include_zero_fire_townships": n_zero_train > 0,
        "selection_years": f"{years_cfg['start']}-{train_end}",
        "train_n_fire_records": train_stats["n_fire_records"],
        "train_n_positive_township_dates": train_stats["n_positive_township_dates"],
        "train_positive_township_day_rate": train_stats["positive_township_day_rate"],
        "train_year_counts": train_stats["year_counts"],
        "train_month_counts": train_stats["month_counts"],
        "descriptive_years": f"{years_cfg['start']}-{years_cfg['end']}",
        "full_n_fire_records": full_stats["n_fire_records"],
        "full_n_positive_township_dates": full_stats["n_positive_township_dates"],
        "full_positive_township_day_rate": full_stats["positive_township_day_rate"],
        "full_year_counts": full_stats["year_counts"],
        "full_month_counts": full_stats["month_counts"],
        "min_lon": float(bounds[0]),
        "min_lat": float(bounds[1]),
        "max_lon": float(bounds[2]),
        "max_lat": float(bounds[3]),
        "trm_list": ";".join(sorted(ids)),
    }


def build_study_area_candidates(townships, fires: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compare several contiguous regions. Does not finalize a study area."""
    assigned = fires[valid_trm_mask(pad_ats_trm(fires["TRM"]))].copy()
    train_summary = train_period_fire_summary(assigned)
    regions: dict[str, object] = {}
    rows: list[dict] = []

    specs = [(5, 2), (10, 2), (20, 1)]
    for min_fires, n_keep in specs:
        components = enumerate_activity_components(townships, train_summary, min_fires)
        logger.info("min_fires=%s components=%s", min_fires, len(components))
        for rank, component in enumerate(components[:n_keep], start=1):
            name = f"train_mf{min_fires}_rank{rank}_expanded"
            region = expand_cluster(townships, component["activity_ids"])
            isolated = component["n_activity"] < 8
            rows.append(
                evaluate_region(
                    name,
                    region,
                    assigned,
                    train_summary,
                    min_fires=min_fires,
                    component_rank=rank,
                    isolated=isolated,
                )
            )
            regions[name] = region

            if rank == 1:
                core_name = f"train_mf{min_fires}_rank1_activity_only"
                core = expand_cluster(
                    townships,
                    component["activity_ids"],
                    include_touching_negatives=False,
                    fill_holes=False,
                )
                rows.append(
                    evaluate_region(
                        core_name,
                        core,
                        assigned,
                        train_summary,
                        min_fires=min_fires,
                        component_rank=rank,
                        isolated=isolated,
                    )
                )
                regions[core_name] = core

    comparison = pd.DataFrame(rows)
    return comparison, regions

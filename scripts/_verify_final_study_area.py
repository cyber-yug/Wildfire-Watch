"""One-shot verification and persistence of the approved study area.

Not a pipeline stage. Does not download Daymet or train models.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from wildfirewatch.spatial.study_area import (
    evaluate_region,
    expand_cluster,
    fire_season_day_count,
    queen_component_count,
    selection_end_year,
    train_period_fire_summary,
)
from wildfirewatch.spatial.township import load_township_centroids, load_townships
from wildfirewatch.utils.identifiers import pad_ats_trm, valid_trm_mask
from wildfirewatch.utils.paths import data_config, project_config, resolve_path
from wildfirewatch.visualization.geographic_maps import plot_selected_study_area
from wildfirewatch.visualization.study_area_map import write_final_study_area_map


CANDIDATE = "train_mf10_rank1_expanded"
EXPECTED = {
    "n_townships": 76,
    "train_n_fire_records": 2060,
    "train_n_positive_township_dates": 1266,
    "n_townships_zero_train_fires": 12,
    "train_positive_township_day_rate": 0.00519,
}


def main() -> None:
    lists = pd.read_csv(
        resolve_path(project_config()["paths"]["outputs"])
        / "tables"
        / "study_area_candidate_township_lists.csv"
    )
    row = lists.set_index("candidate_id").loc[CANDIDATE]
    approved = [pad_ats_trm(pd.Series([part])).iloc[0] for part in str(row["trm_list"]).split(";")]
    approved_set = set(approved)
    if len(approved) != EXPECTED["n_townships"] or len(approved_set) != EXPECTED["n_townships"]:
        raise SystemExit(f"Candidate list is not 76 unique TRMs: {len(approved)} / {len(approved_set)}")

    townships = load_townships()
    official = set(townships["TRM"].astype(str))
    missing = sorted(approved_set - official)
    if missing:
        raise SystemExit(f"TRMs missing from official polygons: {missing}")

    region = townships[townships["TRM"].astype(str).isin(approved_set)].copy()
    n_components = queen_component_count(region)
    if n_components != 1:
        raise SystemExit(f"Approved townships are not one queen component: {n_components}")

    interim = resolve_path(project_config()["paths"]["interim"])
    fires = pd.read_csv(interim / "wildfires_with_township_assignment.csv", parse_dates=["event_date"])
    fires["TRM"] = pad_ats_trm(fires["TRM"])
    unmatched = fires[~valid_trm_mask(fires["TRM"])]
    assigned = fires[valid_trm_mask(fires["TRM"])]
    snapped_unmatched = unmatched[unmatched["TRM"].astype(str).isin(approved_set)]
    if len(snapped_unmatched):
        raise SystemExit("Unmatched records were assigned into the approved region.")

    train_summary = train_period_fire_summary(assigned)
    # Work out each township's role from the original expansion and line it up with the final 76.
    comparison = pd.read_csv(
        resolve_path(project_config()["paths"]["outputs"])
        / "tables"
        / "study_area_candidate_comparison.csv"
    )
    # Rebuild the activity core from the townships in the final list that have
    # >= 10 training fires, then expand it again. This core can differ slightly
    # from the original mf10 core, so any differences are reported below.
    core_ids = [
        trm
        for trm in approved
        if int(train_summary.set_index("TRM")["n_fires"].get(trm, 0)) >= 10
    ]
    expanded = expand_cluster(townships, core_ids)
    expanded_ids = set(expanded["TRM"].astype(str))
    # The saved 76-township list is what counts; just report any differences.
    expansion_only = sorted(expanded_ids - approved_set)
    list_only = sorted(approved_set - expanded_ids)

    # Take the role from the expansion where we have one.
    role_map = expanded.set_index("TRM")["role"].to_dict() if "role" in expanded.columns else {}
    region = region.copy()
    region["role"] = region["TRM"].astype(str).map(lambda trm: role_map.get(trm, "selected"))

    stats = evaluate_region(
        CANDIDATE,
        region,
        assigned,
        train_summary,
        min_fires=10,
        component_rank=1,
        isolated=False,
    )

    rate = float(stats["train_positive_township_day_rate"])
    checks = {
        "n_townships": int(stats["n_townships"]) == EXPECTED["n_townships"],
        "train_n_fire_records": int(stats["train_n_fire_records"]) == EXPECTED["train_n_fire_records"],
        "train_n_positive_township_dates": int(stats["train_n_positive_township_dates"])
        == EXPECTED["train_n_positive_township_dates"],
        "n_townships_zero_train_fires": int(stats["n_townships_zero_train_fires"])
        == EXPECTED["n_townships_zero_train_fires"],
        "train_positive_township_day_rate": round(rate, 5) == EXPECTED["train_positive_township_day_rate"],
        "all_76_kept": len(region) == 76,
        "zeros_kept": int(stats["n_townships_zero_train_fires"]) == 12,
        "queen_components": n_components == 1,
        "official_polygons": not missing,
        "unmatched_not_snapped": len(snapped_unmatched) == 0,
        "unmatched_count": int(len(unmatched)),
        "nearest_assignment_config": data_config()["spatial_join"]["nearest_assignment"] is False,
        "expansion_drift_only_in_rebuild": expansion_only,
        "list_not_in_rebuild": list_only,
    }
    if not all(
        [
            checks["n_townships"],
            checks["train_n_fire_records"],
            checks["train_n_positive_township_dates"],
            checks["n_townships_zero_train_fires"],
            checks["train_positive_township_day_rate"],
            checks["queen_components"],
            checks["official_polygons"],
            checks["unmatched_not_snapped"],
        ]
    ):
        raise SystemExit(f"Verification failed: {json.dumps(checks, indent=2)}")

    n_days = fire_season_day_count(project_config()["years"]["start"], selection_end_year())
    independent_rate = stats["train_n_positive_township_dates"] / (76 * n_days)

    centroids = load_township_centroids()
    lookup = train_summary.set_index("TRM")["n_fires"]
    full_lookup = (
        assigned.groupby("TRM")["fire_id"].count()
        if "fire_id" in assigned.columns
        else assigned.groupby("TRM").size()
    )
    out = region.merge(centroids[["TRM", "latitude", "longitude"]], on="TRM", how="left")
    out["n_train_fires"] = out["TRM"].map(lambda trm: int(lookup.get(trm, 0)))
    out["n_full_history_fires"] = out["TRM"].map(lambda trm: int(full_lookup.get(trm, 0)))
    out["in_study_area"] = True
    out["candidate_id"] = CANDIDATE
    out["selection_years"] = "2006-2020"
    keep_cols = [
        "TRM",
        "role",
        "n_train_fires",
        "n_full_history_fires",
        "latitude",
        "longitude",
        "OBJECTID",
        "M",
        "RGE",
        "TWP",
        "DESCRIPTOR",
        "in_study_area",
        "candidate_id",
        "selection_years",
    ]
    keep_cols = [col for col in keep_cols if col in out.columns]
    table = out[keep_cols].sort_values("TRM").reset_index(drop=True)
    dest = resolve_path(data_config()["study_area"]["township_list"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(dest, index=False)

    maps = resolve_path(project_config()["paths"]["outputs"]) / "maps"
    png = plot_selected_study_area(
        townships,
        table["TRM"],
        dest=maps / "study_area_final.png",
        title="Approved study area: train_mf10_rank1_expanded (76 townships)",
    )
    html = write_final_study_area_map(out, dest=maps / "study_area_final.html")

    report = {
        "candidate_id": CANDIDATE,
        "trms": table["TRM"].tolist(),
        "n_townships": 76,
        "queen_components": n_components,
        "stats": {
            "train_n_fire_records": int(stats["train_n_fire_records"]),
            "train_n_positive_township_dates": int(stats["train_n_positive_township_dates"]),
            "n_townships_zero_train_fires": int(stats["n_townships_zero_train_fires"]),
            "n_townships_with_train_fires": int(stats["n_townships_with_train_fires"]),
            "train_positive_township_day_rate": rate,
            "independent_rate": independent_rate,
            "fire_season_days_2006_2020": n_days,
            "bbox": {
                "min_lon": stats["min_lon"],
                "min_lat": stats["min_lat"],
                "max_lon": stats["max_lon"],
                "max_lat": stats["max_lat"],
            },
        },
        "unmatched_fire_ids": unmatched["fire_id"].astype(str).tolist() if "fire_id" in unmatched else [],
        "unmatched_in_region": 0,
        "csv": str(dest),
        "png": str(png),
        "html": str(html),
        "roles": table["role"].value_counts().to_dict() if "role" in table.columns else {},
        "zero_fire_trms": table.loc[table["n_train_fires"] == 0, "TRM"].tolist(),
        "expansion_rebuild_note": {
            "core_ids_n": len(core_ids),
            "expansion_only": expansion_only,
            "list_only": list_only,
        },
        "weather": {
            "config_year_end": data_config()["weather"]["year_end"],
            "local_extracts": sorted(
                p.stem
                for p in (resolve_path(project_config()["paths"]["raw_weather"]) / "extracts").glob("*.csv")
            ),
            "overlap_with_study": sorted(
                set(
                    p.stem
                    for p in (resolve_path(project_config()["paths"]["raw_weather"]) / "extracts").glob("*.csv")
                )
                & approved_set
            ),
        },
        "config": {
            "finalized": data_config()["study_area"].get("finalized"),
            "selected_candidate": data_config()["study_area"].get("selected_candidate"),
            "nearest_assignment": data_config()["spatial_join"]["nearest_assignment"],
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from wildfirewatch.spatial.study_area import (
    build_study_area_candidates,
    contiguous_activity_clusters,
    train_period_fire_summary,
)
from wildfirewatch.spatial.township import load_townships
from wildfirewatch.utils.identifiers import pad_ats_trm, valid_trm_mask
from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import data_config, project_config, resolve_path
from wildfirewatch.visualization.study_area_map import write_candidate_map

logger = get_logger(__name__)


def _bbox_overlap(a: pd.Series, b: pd.Series) -> bool:
    return not (
        a["max_lon"] < b["min_lon"]
        or b["max_lon"] < a["min_lon"]
        or a["max_lat"] < b["min_lat"]
        or b["max_lat"] < a["min_lat"]
    )


def _recommend(comparison: pd.DataFrame) -> tuple[str, str]:
    """Choose primary/backup without defaulting to the largest cluster."""
    expanded = comparison[comparison["candidate_id"].str.endswith("_expanded")].copy()
    expanded = expanded[~expanded["isolated_or_low_activity"]]
    compact = expanded[
        expanded["n_townships"].between(40, 150)
        & (expanded["train_n_positive_township_dates"] >= 400)
        & (expanded["n_townships_zero_train_fires"] >= 1)
    ].sort_values(
        ["n_townships_zero_train_fires", "train_n_positive_township_dates"],
        ascending=[False, False],
    )
    if compact.empty:
        compact = expanded.sort_values("n_townships")
    primary = compact.iloc[0]
    remaining = expanded[expanded["candidate_id"] != primary["candidate_id"]]
    distant = remaining[~remaining.apply(lambda row: _bbox_overlap(row, primary), axis=1)]
    pool = distant if len(distant) else remaining
    pool = pool.sort_values("train_n_positive_township_dates", ascending=False)
    backup = pool.iloc[0] if len(pool) else primary
    return str(primary["candidate_id"]), str(backup["candidate_id"])


def _write_recommendation(comparison: pd.DataFrame, primary: str, backup: str, dest: Path) -> None:
    prim = comparison.set_index("candidate_id").loc[primary]
    bak = comparison.set_index("candidate_id").loc[backup]
    table_lines = [
        "| candidate | townships | train fires | train +dates | train +rate | zero-fire (train) | bbox |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for _, row in comparison.iterrows():
        if not str(row["candidate_id"]).endswith("_expanded"):
            continue
        table_lines.append(
            f"| `{row['candidate_id']}` | {int(row.n_townships)} | "
            f"{int(row.train_n_fire_records)} | {int(row.train_n_positive_township_dates)} | "
            f"{row.train_positive_township_day_rate:.5f} | {int(row.n_townships_zero_train_fires)} | "
            f"{row.min_lat:.1f}–{row.max_lat:.1f}N, {row.min_lon:.1f}–{row.max_lon:.1f}W |"
        )
    lines = [
        "# Study-area recommendation",
        "",
        "Status: **not finalized**. `config/data.yaml` keeps `study_area.finalized: false`.",
        "`data/processed/spatial/final_study_area_townships.csv` was **not** written.",
        "",
        "## Leakage distinction",
        "",
        "Cluster membership used **training-year reports only** (2006–2020).",
        "Validation (2021–2022) and test (2023+) labels did **not** decide which",
        "townships enter the region. That is historical **sampling design**:",
        "choosing a geography. It is not model feature construction. Features",
        "remain Daymet weather known by the end of date `t`. The target remains",
        "`reported_next_day` on `t+1`. Test-period fires can still occur inside",
        "the chosen geography; they were not used to include or exclude townships.",
        "",
        "## Unmatched records",
        "",
        "Three unmatched wildfires stay in `data/interim/unmatched_wildfires.csv`",
        "and `outputs/tables/unmatched_wildfires_preserved.csv`. They were not",
        "snapped to a nearest township and are outside every candidate.",
        "",
        "## Contiguity method",
        "",
        "Components are queen-adjacent ATS polygons with at least `min_fires`",
        "train-era reports. Each expanded candidate then adds touching zero-fire",
        "townships and interior holes. Low-activity townships are kept in the",
        "comparison; they are not deleted.",
        "",
        "## Candidate comparison (expanded regions only)",
        "",
        *table_lines,
        "",
        "Activity-only variants (no zero-fire townships) are in the CSV for",
        "contrast. They raise the positive rate by dropping negatives and are",
        "not recommended as the study region.",
        "",
        "## Isolated components",
        "",
        "Train-era `min_fires=5` produced 121 components. Most are tiny islands.",
        "They add spatial fragmentation and too few positives for a township-day",
        "classifier. Only the two largest components at each threshold were scored.",
        "",
        "## Primary candidate",
        "",
        f"- ID: `{primary}`",
        f"- Townships: {int(prim.n_townships)} (activity {int(prim.n_activity_townships)},",
        f"  zero-fire in train era {int(prim.n_townships_zero_train_fires)})",
        f"- Train-era fire records: {int(prim.train_n_fire_records)}",
        f"- Train-era positive township-dates: {int(prim.train_n_positive_township_dates)}",
        f"- Train-era positive township-day rate: {prim.train_positive_township_day_rate:.5f}",
        f"- Approximate bbox: {prim.min_lat:.2f}–{prim.max_lat:.2f}N, {prim.min_lon:.2f}–{prim.max_lon:.2f}E",
        f"- Seasonal pattern (train months 1–12): {prim.train_month_counts}",
        "",
        "This is a compact contiguous foothills/east-slopes block. It is **not**",
        "the highest fire-count cluster. It keeps local zero-fire townships as",
        "negatives and is small enough for a later Daymet extract.",
        "",
        "## Backup candidate",
        "",
        f"- ID: `{backup}`",
        f"- Townships: {int(bak.n_townships)}",
        f"- Train-era positive township-dates: {int(bak.train_n_positive_township_dates)}",
        f"- Train-era positive township-day rate: {bak.train_positive_township_day_rate:.5f}",
        f"- Approximate bbox: {bak.min_lat:.2f}–{bak.max_lat:.2f}N, {bak.min_lon:.2f}–{bak.max_lon:.2f}E",
        "",
        "The backup is a different geographic belt, not a nested subset of the",
        "primary, so it is a real alternative sampling design.",
        "",
        "## Trade-offs",
        "",
        "- Larger `min_fires=5` belts (~600+ townships) have more fires but rarer",
        "  positives (~0.15–0.23% of township-days) and a heavier Daymet bill.",
        "- `min_fires=20` cores are tighter but keep fewer zero-fire neighbors.",
        "- Activity-only maps delete negatives and overstate class balance.",
        "",
        "Approve a candidate in chat before any Daymet expansion or setting",
        "`study_area.finalized: true`.",
        "",
    ]
    dest.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    if data_config()["study_area"].get("finalized", False):
        selected = data_config()["study_area"].get("selected_candidate")
        listing = data_config()["study_area"].get("township_list")
        raise SystemExit(
            f"Study area is locked ({selected}). "
            f"Approved township list: {listing}. "
            "Re-running candidate search is disabled."
        )

    interim = resolve_path(project_config()["paths"]["interim"])
    outputs = resolve_path(project_config()["paths"]["outputs"])
    fires = pd.read_csv(interim / "wildfires_with_township_assignment.csv", parse_dates=["event_date"])
    unmatched = fires[~valid_trm_mask(pad_ats_trm(fires["TRM"]))]
    assigned = fires[valid_trm_mask(pad_ats_trm(fires["TRM"]))]
    logger.info("Assigned=%s unmatched=%s (preserved, not snapped)", len(assigned), len(unmatched))

    townships = load_townships()
    train_summary = train_period_fire_summary(assigned)
    train_summary.to_csv(interim / "township_wildfire_summary_train.csv", index=False)
    diagnostics = contiguous_activity_clusters(townships, train_summary)
    diagnostics.to_csv(interim / data_config()["study_area"]["output_file"], index=False)

    comparison, regions = build_study_area_candidates(townships, assigned)
    tables = outputs / "tables"
    maps = outputs / "maps"
    tables.mkdir(parents=True, exist_ok=True)
    maps.mkdir(parents=True, exist_ok=True)
    comparison_path = tables / "study_area_candidate_comparison.csv"
    if "trm_list" in comparison.columns:
        comparison.drop(columns=["trm_list"]).to_csv(comparison_path, index=False)
        comparison[["candidate_id", "trm_list"]].to_csv(
            tables / "study_area_candidate_township_lists.csv", index=False
        )
    else:
        comparison.to_csv(comparison_path, index=False)
    unmatched.to_csv(tables / "unmatched_wildfires_preserved.csv", index=False)

    primary, backup = _recommend(comparison)
    _write_recommendation(comparison, primary, backup, tables / "study_area_recommendation.md")
    write_candidate_map(regions, maps / "study_area_candidates.html")

    logger.info("Primary recommendation: %s", primary)
    logger.info("Backup recommendation: %s", backup)
    logger.info("Did not write final_study_area_townships.csv (finalized=false).")


if __name__ == "__main__":
    main()

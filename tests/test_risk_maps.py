from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from tests.test_township_ranking import TOWNSHIPS, toy_predictions
from wildfirewatch.evaluation.township_ranking import township_risk_summary
from wildfirewatch.visualization.risk_maps import (
    DEFAULT_RULE_LABEL,
    daily_risk_payload,
    plot_risk_maps,
    write_daily_risk_map,
    write_risk_map,
)


def toy_townships() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "TRM": TOWNSHIPS,
            "geometry": [
                box(-115.0, 51.0, -114.85, 51.09),
                box(-114.85, 51.0, -114.7, 51.09),
                box(-114.7, 51.0, -114.55, 51.09),
            ],
        },
        crs="EPSG:4326",
    )


def toy_test_predictions() -> pd.DataFrame:
    """The toy validation rows relabelled as a locked test run."""
    predictions = toy_predictions()
    validation = predictions[predictions["split"] == "validation"]
    return validation.assign(split="test", date=validation["date"] + pd.DateOffset(years=2))


def test_png_is_written(tmp_path):
    summary = township_risk_summary(toy_predictions())
    dest = plot_risk_maps(toy_townships(), summary, tmp_path / "risk.png", basemap=False, highlight_top_k=1)
    assert dest.is_file()
    assert dest.stat().st_size > 0


def test_html_has_model_and_observed_layers(tmp_path):
    summary = township_risk_summary(toy_predictions())
    dest = write_risk_map(toy_townships(), summary, tmp_path / "risk.html")
    html = dest.read_text(encoding="utf-8")
    assert "Random forest risk" in html
    assert "Observed fire days" in html
    # The month-only baseline has no spatial signal and is not mapped.
    assert "Seasonal baseline" not in html


def test_daily_payload_has_one_score_per_day_and_township():
    payload = daily_risk_payload(toy_townships(), toy_predictions())
    assert payload["dates"] == ["2021-06-01", "2021-06-02", "2021-06-03", "2021-06-04"]
    assert payload["next_dates"][0] == "2021-06-02"
    assert payload["period"] == "2021–2022"
    assert payload["split_name"] == "Validation"
    assert payload["trms"] == TOWNSHIPS
    assert [entry["key"] for entry in payload["models"]] == ["random_forest"]
    scores = payload["models"][0]["scores"]
    assert len(scores) == 4 and all(len(row) == 3 for row in scores)
    assert scores[0] == [0.8, 0.5, 0.1]
    # Day 1: fires in townships 0 and 1; day 2: township 0; days 3-4: none.
    assert payload["fires"] == [[0, 1], [0], [], []]
    assert payload["models"][0]["daily_recall"] == pytest.approx(1.0)  # top 10 covers all 3 townships
    assert len(payload["geojson"]["features"]) == 3
    # Toy rule flags: scores 0.8 and 0.5 are at or above 0.4, 0.1 is not.
    assert payload["models"][0]["rule_flags"] == ["110"] * 4
    assert payload["models"][0]["rule_label"] == DEFAULT_RULE_LABEL
    assert set(payload["outcome_colors"]) == {"hit", "miss", "false_alarm", "correct_no_fire"}


def test_daily_payload_keeps_small_scores_distinct():
    predictions = toy_predictions()
    forest = predictions["model"] == "random_forest"
    predictions.loc[forest, "probability"] = predictions.loc[forest, "TRM"].map(
        {"068104": 0.0072213, "069104": 0.0072209, "070104": 0.000531}
    )
    payload = daily_risk_payload(toy_townships(), predictions)
    assert payload["models"][0]["scores"][0] == [0.0072213, 0.0072209, 0.000531]


def test_daily_html_has_slider_panel(tmp_path):
    dest = write_daily_risk_map(toy_townships(), toy_predictions(), tmp_path / "daily.html")
    html = dest.read_text(encoding="utf-8")
    assert "daily-risk-panel" in html
    assert "drp-slider" in html
    assert "Prediction outcome (right or wrong)" in html
    assert "Miss (false negative)" in html
    assert "own decision rule" in html
    assert "2021-06-04" in html
    assert "Random forest" in html


def test_daily_map_rejects_test_rows(tmp_path):
    predictions = toy_predictions()
    test_rows = predictions.head(1).assign(split="test", date=pd.Timestamp("2024-06-01"))
    with pytest.raises(ValueError, match="reserved"):
        write_daily_risk_map(
            toy_townships(), pd.concat([predictions, test_rows], ignore_index=True), tmp_path / "x.html"
        )


def test_locked_test_period_maps_need_allow_test(tmp_path):
    predictions = toy_test_predictions()
    with pytest.raises(ValueError, match="reserved"):
        daily_risk_payload(toy_townships(), predictions, split="test")
    payload = daily_risk_payload(toy_townships(), predictions, split="test", allow_test=True)
    assert payload["period"] == "2023–2025"
    assert payload["split_name"] == "Test"
    assert payload["dates"][0] == "2023-06-01"
    summary = township_risk_summary(predictions, split="test", allow_test=True)
    png = plot_risk_maps(toy_townships(), summary, tmp_path / "test.png", split="test", basemap=False)
    assert png.is_file()


def test_maps_need_a_mappable_model(tmp_path):
    summary = township_risk_summary(toy_predictions())
    baseline_only = summary[summary["model"] == "baseline"]
    with pytest.raises(ValueError, match="None of"):
        plot_risk_maps(toy_townships(), baseline_only, tmp_path / "x.png", basemap=False)

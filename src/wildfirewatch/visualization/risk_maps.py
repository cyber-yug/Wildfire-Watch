"""Township risk maps for the validation or the locked test period (static PNG and interactive HTML).

Input is the per-(model, township) table from
``wildfirewatch.evaluation.township_ranking.township_risk_summary``. Models are
coloured by risk percentile within each model, because the score scale differs
between models: B10 and the historical list give probabilities, while the
``class_weight='balanced'`` models give scores that are not calibrated.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from wildfirewatch.evaluation.township_ranking import (
    PREDICTED_LABEL_COLUMN,
    SCORE_COLUMN,
    TEST_SPLIT,
    VALIDATION_SPLIT,
    daily_recall_at_top_k,
    select_split_rows,
)
from wildfirewatch.models.input import modeling_target_name
from wildfirewatch.utils.identifiers import pad_ats_trm
from wildfirewatch.utils.logging import get_logger
from wildfirewatch.utils.paths import model_config, project_config, resolve_path

logger = get_logger(__name__)

# The seasonal baseline scores by month only, so every township gets the same
# value. It is left off the maps and kept in the prioritization metrics.
MAP_MODELS = ("b10", "historical_list", "random_forest", "logistic_regression", "decision_tree")
MODEL_LABELS = {
    "b10": "B10 (final model)",
    "historical_list": "Historical list (2007–2020)",
    "baseline": "Seasonal baseline",
    "logistic_regression": "Logistic regression",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
}
# What "predicted" means for each model on the daily map when its own rule is chosen.
RULE_LABELS = {
    "b10": "B10 alert cutoff (score at or above 0.00722, about 10 alerts a day)",
}
DEFAULT_RULE_LABEL = "maximum-F1 threshold chosen on 2021–2022"
SPLIT_NAMES = {VALIDATION_SPLIT: "Validation", TEST_SPLIT: "Test"}
OBSERVED_LABEL = "Observed fire days"
DEFAULT_SHOWN_MODEL = "b10"
RISK_COLORMAP = "YlOrRd"
OBSERVED_COLORMAP = "Purples"
WEB_MERCATOR = "EPSG:3857"
WGS84 = "EPSG:4326"


def _maps_dir() -> Path:
    return resolve_path(project_config()["paths"]["outputs"]) / "maps"


def period_label(split: str = VALIDATION_SPLIT) -> str:
    years = model_config()["split"]
    if split == TEST_SPLIT:
        return f"{int(years['test_start_year'])}–{int(years['test_end_year'])}"
    return f"{int(years['train_end_year']) + 1}–{int(years['validation_end_year'])}"


def split_name(split: str) -> str:
    return SPLIT_NAMES.get(split, split.capitalize())


def model_label(model: str) -> str:
    return MODEL_LABELS.get(model, model.replace("_", " ").capitalize())


def _models_to_map(summary: pd.DataFrame, models: tuple[str, ...]) -> list[str]:
    available = set(summary["model"].unique())
    chosen = [model for model in models if model in available]
    if not chosen:
        raise ValueError(f"None of {list(models)} are in the summary (found {sorted(available)})")
    return chosen


def _join_geometry(townships: gpd.GeoDataFrame, table: pd.DataFrame) -> gpd.GeoDataFrame:
    polygons = townships[["TRM", "geometry"]].copy()
    polygons["TRM"] = pad_ats_trm(polygons["TRM"])
    table = table.copy()
    table["TRM"] = pad_ats_trm(table["TRM"])
    missing = sorted(set(table["TRM"]) - set(polygons["TRM"]))
    if missing:
        logger.warning("%s townships have no polygon and are not drawn: %s", len(missing), missing[:10])
    return polygons.merge(table, on="TRM", how="inner")


def _observed_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Observed values are the same for every model; take them once per township."""
    columns = ["TRM", "n_days", "observed_fire_days", "observed_rate", "observed_rank"]
    return summary[columns].drop_duplicates(subset="TRM").reset_index(drop=True)


def _add_basemap(ax, crs) -> bool:
    try:
        import contextily
    except ImportError:
        logger.warning("contextily is not installed; drawing the map without a basemap")
        return False
    try:
        contextily.add_basemap(
            ax,
            crs=crs,
            source=contextily.providers.Esri.WorldGrayCanvas,
            attribution_size=5,
        )
    except Exception as error:  # tile download failures (offline, provider errors)
        logger.warning("Could not load basemap tiles (%s); drawing without a basemap", error)
        return False
    return True


def plot_risk_maps(
    townships: gpd.GeoDataFrame,
    summary: pd.DataFrame,
    dest: Path | None = None,
    *,
    split: str = VALIDATION_SPLIT,
    models: tuple[str, ...] = MAP_MODELS,
    basemap: bool = True,
    highlight_top_k: int = 10,
) -> Path:
    """Small-multiple PNG: observed fire days next to each model's risk percentile.

    The ``highlight_top_k`` highest-ranked townships of each model get a dark outline.
    """
    chosen = _models_to_map(summary, models)
    crs = WEB_MERCATOR if basemap else project_config()["crs"]["projected"]
    observed = _join_geometry(townships, _observed_table(summary)).to_crs(crs)

    n_panels = 1 + len(chosen)
    n_cols = 3 if n_panels > 4 else 2
    n_rows = math.ceil(n_panels / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 5.5 * n_rows), squeeze=False)
    flat_axes = list(axes.ravel())
    period = period_label(split)
    use_basemap = basemap

    ax = flat_axes[0]
    observed.plot(
        column="observed_fire_days",
        cmap=OBSERVED_COLORMAP,
        edgecolor="#555555",
        linewidth=0.3,
        alpha=0.85,
        legend=True,
        legend_kwds={"label": "Fire days", "shrink": 0.7},
        ax=ax,
    )
    ax.set_title(f"{OBSERVED_LABEL} ({period})")
    if use_basemap:
        use_basemap = _add_basemap(ax, observed.crs)
    ax.set_axis_off()

    norm = Normalize(vmin=0.0, vmax=1.0)
    model_axes = []
    for ax, model in zip(flat_axes[1:], chosen):
        frame = _join_geometry(townships, summary[summary["model"] == model]).to_crs(crs)
        frame.plot(
            column="risk_percentile",
            cmap=RISK_COLORMAP,
            norm=norm,
            edgecolor="#555555",
            linewidth=0.3,
            alpha=0.85,
            ax=ax,
        )
        if highlight_top_k:
            top = frame[frame["risk_rank"] <= highlight_top_k]
            top.boundary.plot(ax=ax, color="#111111", linewidth=1.2)
        ax.set_title(f"{model_label(model)}: risk percentile")
        if use_basemap:
            use_basemap = _add_basemap(ax, frame.crs)
        ax.set_axis_off()
        model_axes.append(ax)

    for ax in flat_axes[n_panels:]:
        ax.set_visible(False)

    colorbar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=RISK_COLORMAP),
        ax=model_axes,
        shrink=0.6,
        label="Risk percentile within model (1 = highest)",
    )
    colorbar.outline.set_linewidth(0.5)
    fig.suptitle(
        f"{split_name(split)}-period township risk ({period}); outlined = top {highlight_top_k} per model",
        fontsize=12,
    )

    dest = Path(dest) if dest is not None else _maps_dir() / f"{split}_risk_maps.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return dest


def _geojson_layer(frame: gpd.GeoDataFrame, simplify_tolerance: float) -> str:
    frame = frame.to_crs(WGS84).copy()
    frame["geometry"] = frame.geometry.simplify(simplify_tolerance, preserve_topology=True)
    frame["TRM"] = frame["TRM"].astype(str)
    return frame.to_json()


def _base_map(polygons: gpd.GeoDataFrame):
    """Folium map on a keyless neutral basemap, framed on the given polygons."""
    import folium
    import xyzservices.providers as tile_providers

    min_x, min_y, max_x, max_y = polygons.to_crs(WGS84).total_bounds
    fmap = folium.Map(location=[(min_y + max_y) / 2, (min_x + max_x) / 2], zoom_start=8, tiles=None)
    # CartoDB tiles now require an access key; Esri's gray canvas does not.
    folium.TileLayer(tiles=tile_providers.Esri.WorldGrayCanvas, name="Basemap (Esri gray canvas)").add_to(fmap)
    fmap.fit_bounds([[min_y, min_x], [max_y, max_x]], padding=(20, 20))
    return fmap


def build_risk_map(
    townships: gpd.GeoDataFrame,
    summary: pd.DataFrame,
    *,
    split: str = VALIDATION_SPLIT,
    models: tuple[str, ...] = MAP_MODELS,
    shown_model: str = DEFAULT_SHOWN_MODEL,
    simplify_tolerance: float = 0.002,
):
    """Interactive folium map with one layer per model plus an observed layer.

    Returns the ``folium.Map`` so notebooks can display it inline.
    """
    import folium
    from branca.colormap import linear

    chosen = _models_to_map(summary, models)
    if shown_model not in chosen:
        shown_model = chosen[0]
    period = period_label(split)

    observed = _join_geometry(townships, _observed_table(summary))
    fmap = _base_map(observed)

    risk_colors = linear.YlOrRd_09.scale(0.0, 1.0)
    risk_colors.caption = "Risk percentile within model (1 = highest)"
    max_observed = max(1, int(observed["observed_fire_days"].max()))
    observed_colors = linear.Purples_09.scale(0, max_observed)
    observed_colors.caption = f"{OBSERVED_LABEL} ({period})"

    for model in chosen:
        frame = _join_geometry(townships, summary[summary["model"] == model])
        frame["model_name"] = model_label(model)
        frame["mean_score"] = frame["mean_score"].round(4)
        frame["risk_percentile"] = frame["risk_percentile"].round(3)
        group = folium.FeatureGroup(name=f"{model_label(model)} risk", show=model == shown_model)
        folium.GeoJson(
            _geojson_layer(frame, simplify_tolerance),
            style_function=lambda feature, colors=risk_colors: {
                "fillColor": colors(feature["properties"]["risk_percentile"]),
                "color": "#555555",
                "weight": 0.6,
                "fillOpacity": 0.7,
            },
            highlight_function=lambda _feature: {"weight": 2.5, "color": "#111111"},
            tooltip=folium.GeoJsonTooltip(
                fields=[
                    "TRM",
                    "model_name",
                    "mean_score",
                    "risk_rank",
                    "risk_percentile",
                    "observed_fire_days",
                    "n_days",
                ],
                aliases=[
                    "Township (TRM)",
                    "Model",
                    "Mean score",
                    "Risk rank",
                    "Risk percentile",
                    "Observed fire days",
                    "Fire-season days",
                ],
            ),
        ).add_to(group)
        group.add_to(fmap)

    observed_group = folium.FeatureGroup(name=OBSERVED_LABEL, show=False)
    folium.GeoJson(
        _geojson_layer(observed, simplify_tolerance),
        style_function=lambda feature, colors=observed_colors: {
            "fillColor": colors(feature["properties"]["observed_fire_days"]),
            "color": "#555555",
            "weight": 0.6,
            "fillOpacity": 0.7,
        },
        highlight_function=lambda _feature: {"weight": 2.5, "color": "#111111"},
        tooltip=folium.GeoJsonTooltip(
            fields=["TRM", "observed_fire_days", "observed_rank", "n_days"],
            aliases=["Township (TRM)", "Observed fire days", "Observed rank", "Fire-season days"],
        ),
    ).add_to(observed_group)
    observed_group.add_to(fmap)

    risk_colors.add_to(fmap)
    observed_colors.add_to(fmap)
    folium.LayerControl(collapsed=False).add_to(fmap)
    return fmap


def write_risk_map(
    townships: gpd.GeoDataFrame,
    summary: pd.DataFrame,
    dest: Path | None = None,
    **options,
) -> Path:
    """Save the interactive map from ``build_risk_map`` as HTML."""
    fmap = build_risk_map(townships, summary, **options)
    split = options.get("split", VALIDATION_SPLIT)
    dest = Path(dest) if dest is not None else _maps_dir() / f"{split}_risk_map.html"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fmap.save(str(dest))
    return dest


# ---------------------------------------------------------------------------
# Daily slider map: one prediction date at a time, townships ranked within the day.
# ---------------------------------------------------------------------------

DAILY_TOP_K = 10
# ColorBrewer 9-class YlOrRd, the same colour family as the other risk maps.
DAILY_COLORS = (
    "#ffffcc",
    "#ffeda0",
    "#fed976",
    "#feb24c",
    "#fd8d3c",
    "#fc4e2a",
    "#e31a1c",
    "#bd0026",
    "#800026",
)
SCORE_DIGITS = 6
# Confusion-matrix outcome colours: the first three categorical slots of the dataviz
# reference palette (validated colour-vision safe for every pair on a choropleth)
# plus a receding neutral for true negatives.
OUTCOME_COLORS = {
    "hit": "#2a78d6",
    "miss": "#eb6834",
    "false_alarm": "#1baf7a",
    "correct_no_fire": "#dddcd7",
}


def daily_risk_payload(
    townships: gpd.GeoDataFrame,
    predictions: pd.DataFrame,
    *,
    split: str = VALIDATION_SPLIT,
    allow_test: bool = False,
    models: tuple[str, ...] = MAP_MODELS,
    study_trms: pd.Series | list[str] | None = None,
    top_k: int = DAILY_TOP_K,
    simplify_tolerance: float = 0.002,
) -> dict:
    """Data for the daily slider map: polygons once, then each model's score per date and township."""
    target = modeling_target_name()
    frame = select_split_rows(
        predictions, split=split, allow_test=allow_test, study_trms=study_trms, target=target
    )
    available = set(frame["model"].unique())
    chosen = [model for model in models if model in available]
    if not chosen:
        raise ValueError(f"None of {list(models)} are in the predictions (found {sorted(available)})")

    polygons = townships[["TRM", "geometry"]].copy()
    polygons["TRM"] = pad_ats_trm(polygons["TRM"])
    missing = sorted(set(frame["TRM"]) - set(polygons["TRM"]))
    if missing:
        logger.warning("%s townships have no polygon and are not drawn: %s", len(missing), missing[:10])
    polygons = polygons[polygons["TRM"].isin(set(frame["TRM"]))].sort_values("TRM").reset_index(drop=True)
    trms = polygons["TRM"].astype(str).tolist()
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))

    def grid(model: str, column: str) -> pd.DataFrame:
        part = frame[frame["model"] == model]
        return part.pivot(index="date", columns="TRM", values=column).reindex(index=dates, columns=trms)

    labels = grid(chosen[0], target).to_numpy(dtype=float)
    for model in chosen[1:]:
        if not np.array_equal(np.nan_to_num(labels, nan=-1), np.nan_to_num(grid(model, target).to_numpy(dtype=float), nan=-1)):
            raise ValueError("Models disagree on the observed labels; predictions must come from one dataset")
    fires = [[int(index) for index in np.flatnonzero(row == 1)] for row in labels]

    recall = daily_recall_at_top_k(
        frame, (top_k,), split=split, allow_test=allow_test, target=target
    ).set_index("model")
    model_payload = []
    for model in chosen:
        values = grid(model, SCORE_COLUMN).to_numpy(dtype=float)
        # Six significant digits keep B10's small probabilities (about 0.001-0.02) distinct.
        scores = [[None if np.isnan(v) else float(f"{v:.{SCORE_DIGITS}g}") for v in row] for row in values]
        entry = {
            "key": model,
            "label": model_label(model),
            "scores": scores,
            "daily_recall": float(recall.loc[model, "daily_recall_at_k"]),
        }
        if PREDICTED_LABEL_COLUMN in frame.columns:
            flags = grid(model, PREDICTED_LABEL_COLUMN).to_numpy(dtype=float)
            if not np.isnan(flags).all():
                # One string per day, one character per township: "1" = the model's own
                # decision rule predicts a fire, "0" = it does not, "-" = no prediction.
                entry["rule_flags"] = [
                    "".join("-" if np.isnan(v) else str(int(v)) for v in row) for row in flags
                ]
                entry["rule_label"] = RULE_LABELS.get(model, DEFAULT_RULE_LABEL)
        model_payload.append(entry)
    keys = [entry["key"] for entry in model_payload]
    default_model = keys.index(DEFAULT_SHOWN_MODEL) if DEFAULT_SHOWN_MODEL in keys else 0

    shapes = polygons.to_crs(WGS84)
    shapes["geometry"] = shapes.geometry.simplify(simplify_tolerance, preserve_topology=True)
    shapes["i"] = range(len(shapes))
    shapes["TRM"] = shapes["TRM"].astype(str)
    return {
        "period": period_label(split),
        "split_name": split_name(split),
        "dates": [day.strftime("%Y-%m-%d") for day in dates],
        "next_dates": [(day + pd.Timedelta(days=1)).strftime("%Y-%m-%d") for day in dates],
        "trms": trms,
        "models": model_payload,
        "default_model": default_model,
        "fires": fires,
        "top_k": int(top_k),
        "random_recall": float(recall["random_recall_at_k"].iloc[0]),
        "colors": list(DAILY_COLORS),
        "outcome_colors": dict(OUTCOME_COLORS),
        "geojson": json.loads(shapes[["i", "TRM", "geometry"]].to_json()),
    }


_DAILY_SLIDER_CSS = """
.daily-risk-panel { background: rgba(255,255,255,0.96); padding: 10px 12px; border-radius: 6px;
  box-shadow: 0 1px 5px rgba(0,0,0,0.35); font: 13px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: #222; width: 340px; }
.daily-risk-panel .drp-title { font-weight: 600; font-size: 14px; margin-bottom: 6px; }
.daily-risk-panel .drp-row { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; }
.daily-risk-panel .drp-row span { width: 72px; flex: none; color: #555; }
.daily-risk-panel select { flex: 1; min-width: 0; font: inherit; }
.daily-risk-panel .drp-date { margin: 4px 0; }
.daily-risk-panel .drp-date b { white-space: nowrap; }
.daily-risk-panel input[type=range] { width: 100%; margin: 4px 0; }
.daily-risk-panel .drp-buttons { display: flex; gap: 6px; margin-bottom: 6px; }
.daily-risk-panel button { font: inherit; padding: 2px 8px; border: 1px solid #bbb; border-radius: 4px;
  background: #f7f7f7; cursor: pointer; }
.daily-risk-panel button:hover { background: #ececec; }
.daily-risk-panel .drp-stats { margin: 4px 0; }
.daily-risk-panel .drp-summary { color: #555; font-size: 12px; margin: 4px 0 8px; }
.daily-risk-panel .drp-swatches { display: flex; height: 10px; }
.daily-risk-panel .drp-swatches span { flex: 1; }
.daily-risk-panel .drp-scale { display: flex; justify-content: space-between; font-size: 11px; color: #555; margin-top: 2px; }
.daily-risk-panel .drp-caption { font-size: 11px; color: #555; margin-top: 2px; }
.daily-risk-panel .drp-outcome-row { display: flex; align-items: center; gap: 6px; font-size: 12px; margin: 2px 0; }
.daily-risk-panel .drp-outcome-swatch { display: inline-block; width: 14px; height: 10px; flex: none;
  border: 1px solid rgba(0,0,0,0.25); }
.daily-risk-panel .drp-key { display: flex; align-items: center; gap: 6px; font-size: 12px; margin-top: 6px; }
.daily-risk-panel .drp-fire-key { display: inline-block; width: 14px; height: 10px; flex: none; border: 3px solid #111; background: #fff; }
"""

_DAILY_SLIDER_JS = """
var colors = data.colors;
var topK = data.top_k;
var nTownships = data.trms.length;
var OUTCOMES = {
  hit: { color: data.outcome_colors.hit, name: "Hit (true positive)", detail: "fire, predicted" },
  miss: { color: data.outcome_colors.miss, name: "Miss (false negative)", detail: "fire, not predicted" },
  falseAlarm: { color: data.outcome_colors.false_alarm, name: "False alarm (false positive)", detail: "predicted, no fire" },
  correctNoFire: { color: data.outcome_colors.correct_no_fire, name: "Correct no-fire (true negative)", detail: "no fire, not predicted" }
};
var OUTCOME_ORDER = ["hit", "miss", "falseAlarm", "correctNoFire"];
function hasRule(m) { return Array.isArray(data.models[m].rule_flags); }
var fireSets = data.fires.map(function (list) { return new Set(list); });
var fireDays = [];
data.fires.forEach(function (list, d) { if (list.length) fireDays.push(d); });
var state = {
  model: data.default_model, day: fireDays.length ? fireDays[0] : 0, timer: null, ranks: null,
  view: "outcome", rule: hasRule(data.default_model) ? "rule" : "top"
};
var totalsCache = {};

function colorFor(p) {
  if (p === null) return "#d9d9d9";
  return colors[Math.min(colors.length - 1, Math.floor(p * colors.length))];
}
// Fixed pseudo-random order for breaking score ties (lowbias32 integer hash of day and
// township), so the top-k rule always predicts exactly k townships and the same ones
// on every page load. Decision trees give many townships the same leaf score.
function tieKey(d, i) {
  var x = (Math.imul(d + 1, 0x9e3779b1) ^ Math.imul(i + 1, 0x85ebca77)) >>> 0;
  x ^= x >>> 16; x = Math.imul(x, 0x7feb352d) >>> 0;
  x ^= x >>> 15; x = Math.imul(x, 0x846ca68b) >>> 0;
  x ^= x >>> 16;
  return x >>> 0;
}
function rankDay(m, d) {
  var s = data.models[m].scores[d];
  var out = s.map(function () { return { pct: null, rank: null, score: null, ties: 0 }; });
  var present = [];
  for (var i = 0; i < s.length; i++) if (s[i] !== null) present.push(i);
  var keys = {};
  present.forEach(function (i) { keys[i] = tieKey(d, i); });
  present.forEach(function (i) {
    var v = s[i], atOrBelow = 0, ahead = 0, ties = 0;
    present.forEach(function (j) {
      var w = s[j];
      if (w <= v) atOrBelow++;
      if (j === i) return;
      if (w === v) ties++;
      if (w > v || (w === v && keys[j] < keys[i])) ahead++;
    });
    out[i] = { pct: atOrBelow / present.length, rank: ahead + 1, score: v, ties: ties };
  });
  return out;
}
function isPredicted(rule, m, d, i, ranks) {
  if (rule === "rule") return data.models[m].rule_flags[d].charAt(i) === "1";
  return ranks[i].rank !== null && ranks[i].rank <= topK;
}
function outcomeOf(predicted, fire) {
  if (fire) return predicted ? "hit" : "miss";
  return predicted ? "falseAlarm" : "correctNoFire";
}
function ruleLabel(rule, m) {
  return rule === "top" ? "top " + topK + " townships that day" : data.models[m].rule_label;
}
function periodTotals(m, rule) {
  var key = m + ":" + rule;
  if (totalsCache[key]) return totalsCache[key];
  var totals = { hit: 0, miss: 0, falseAlarm: 0, correctNoFire: 0 };
  for (var d = 0; d < data.dates.length; d++) {
    var ranks = rule === "top" ? rankDay(m, d) : null;
    var scores = data.models[m].scores[d];
    for (var i = 0; i < nTownships; i++) {
      if (scores[i] === null) continue;
      totals[outcomeOf(isPredicted(rule, m, d, i, ranks), fireSets[d].has(i))]++;
    }
  }
  totalsCache[key] = totals;
  return totals;
}
function pct(numerator, denominator) {
  return denominator ? (100 * numerator / denominator).toFixed(1) + "%" : "n/a";
}
function tooltipHtml(i) {
  var r = state.ranks[i];
  var fire = fireSets[state.day].has(i);
  var outcome = r.score === null ? null : outcomeOf(isPredicted(state.rule, state.model, state.day, i, state.ranks), fire);
  return "<b>Township " + data.trms[i] + "</b><br>" + data.models[state.model].label +
    "<br>Score: " + (r.score === null ? "n/a" : r.score.toPrecision(3)) +
    "<br>Rank that day: " + (r.rank === null ? "n/a" : r.rank + " of " + nTownships) +
    (r.ties ? " <span style='color:#666'>(same score as " + r.ties + " other townships; tie order is random)</span>" : "") +
    "<br>Fire reported next day: " + (fire ? "<b>yes</b>" : "no") +
    "<br>Outcome: <b>" + (outcome ? OUTCOMES[outcome].name : "n/a") + "</b>" +
    "<br><span style='color:#666'>Predicted = " + ruleLabel(state.rule, state.model) + "</span>";
}

var layer = L.geoJSON(data.geojson, {
  style: function () { return { color: "#666666", weight: 0.6, fillOpacity: 0.8, fillColor: "#d9d9d9" }; },
  onEachFeature: function (feature, lyr) {
    lyr.bindTooltip(function () { return tooltipHtml(feature.properties.i); }, { sticky: true });
  }
}).addTo(map);

var panel = L.control({ position: "topright" });
panel.onAdd = function () {
  var div = L.DomUtil.create("div", "daily-risk-panel");
  var modelOptions = data.models.map(function (m, i) { return '<option value="' + i + '">' + m.label + "</option>"; }).join("");
  var ruleOptions = '<option value="top">Top ' + topK + " townships that day</option>" +
    '<option value="rule">The model\\'s own decision rule</option>';
  var swatches = colors.map(function (c) { return '<span style="background:' + c + '"></span>'; }).join("");
  var outcomeRows = OUTCOME_ORDER.map(function (key) {
    var o = OUTCOMES[key];
    return '<div class="drp-outcome-row"><span class="drp-outcome-swatch" style="background:' + o.color + '"></span>' +
      "<span><b>" + o.name + "</b>: " + o.detail + "</span></div>";
  }).join("");
  div.innerHTML =
    '<div class="drp-title">Daily next-day risk, ' + data.split_name.toLowerCase() + " " + data.period + "</div>" +
    '<label class="drp-row"><span>Model</span><select id="drp-model">' + modelOptions + "</select></label>" +
    '<label class="drp-row"><span>View</span><select id="drp-view">' +
    '<option value="outcome">Prediction outcome (right or wrong)</option>' +
    '<option value="risk">Risk percentile</option></select></label>' +
    '<label class="drp-row"><span>Predicted</span><select id="drp-rule">' + ruleOptions + "</select></label>" +
    '<div class="drp-date" id="drp-date"></div>' +
    '<input type="range" id="drp-slider" min="0" max="' + (data.dates.length - 1) + '" step="1">' +
    '<div class="drp-buttons"><button id="drp-prev" title="Previous day">&#9664;</button>' +
    '<button id="drp-play">Play</button><button id="drp-next" title="Next day">&#9654;</button>' +
    '<button id="drp-fire">Next fire day</button></div>' +
    '<div class="drp-stats" id="drp-stats"></div>' +
    '<div class="drp-summary" id="drp-summary"></div>' +
    '<div id="drp-legend-outcome">' + outcomeRows + "</div>" +
    '<div id="drp-legend-risk"><div class="drp-swatches">' + swatches + "</div>" +
    '<div class="drp-scale"><span>low</span><span>high</span></div>' +
    '<div class="drp-caption">Risk percentile among the ' + nTownships + " townships that day</div></div>" +
    '<div class="drp-key"><span class="drp-fire-key"></span>Fire reported the next day</div>';
  L.DomEvent.disableClickPropagation(div);
  L.DomEvent.disableScrollPropagation(div);
  return div;
};
panel.addTo(map);

var slider = document.getElementById("drp-slider");
var modelSelect = document.getElementById("drp-model");
var viewSelect = document.getElementById("drp-view");
var ruleSelect = document.getElementById("drp-rule");
var playButton = document.getElementById("drp-play");
var ruleOption = ruleSelect.querySelector('option[value="rule"]');
// The historical list is a ranking only, so it has no decision rule to choose.
function syncRule() {
  ruleOption.disabled = !hasRule(state.model);
  if (ruleOption.disabled && state.rule === "rule") state.rule = "top";
  ruleSelect.value = state.rule;
}
modelSelect.value = String(state.model);
viewSelect.value = state.view;
syncRule();

function render() {
  var d = state.day, m = state.model;
  state.ranks = rankDay(m, d);
  var fires = fireSets[d];
  var counts = { hit: 0, miss: 0, falseAlarm: 0, correctNoFire: 0 };
  layer.eachLayer(function (lyr) {
    var i = lyr.feature.properties.i;
    var fire = fires.has(i);
    var r = state.ranks[i];
    var outcome = r.score === null ? null : outcomeOf(isPredicted(state.rule, m, d, i, state.ranks), fire);
    if (outcome) counts[outcome]++;
    var fill = state.view === "outcome" ? (outcome ? OUTCOMES[outcome].color : "#d9d9d9") : colorFor(r.pct);
    lyr.setStyle({ fillColor: fill, color: fire ? "#111111" : "#666666", weight: fire ? 4 : 0.6 });
    if (fire) lyr.bringToFront();
    if (lyr.isTooltipOpen()) lyr.setTooltipContent(tooltipHtml(i));
  });
  slider.value = d;
  document.getElementById("drp-date").innerHTML =
    "Prediction made on <b>" + data.dates[d] + "</b> for <b>" + data.next_dates[d] + "</b>";
  var predicted = counts.hit + counts.falseAlarm;
  document.getElementById("drp-stats").innerHTML = fires.size === 0
    ? "No wildfire on " + data.next_dates[d] + "; <b>" + counts.falseAlarm + "</b> false alarm(s) among " +
      predicted + " predicted township(s)"
    : "<b>" + fires.size + "</b> township(s) with a fire on " + data.next_dates[d] + ": <b>" + counts.hit +
      "</b> hit, <b>" + counts.miss + "</b> missed; <b>" + counts.falseAlarm + "</b> false alarm(s) among " +
      predicted + " predicted";
  var t = periodTotals(m, state.rule);
  var fireTotal = t.hit + t.miss;
  var predictedTotal = t.hit + t.falseAlarm;
  document.getElementById("drp-summary").innerHTML =
    "Predicted = " + ruleLabel(state.rule, m) + ". Across " + data.period + ": caught " + t.hit + " of " +
    fireTotal + " fire township-days (recall " + pct(t.hit, fireTotal) + "), precision " +
    pct(t.hit, predictedTotal) + ", " + (predictedTotal / data.dates.length).toFixed(1) +
    " townships predicted per day on average" +
    (state.rule === "top" ? ". Random top " + topK + " recall: " + (100 * data.random_recall).toFixed(1) + "%" : "");
  document.getElementById("drp-legend-outcome").style.display = state.view === "outcome" ? "block" : "none";
  document.getElementById("drp-legend-risk").style.display = state.view === "risk" ? "block" : "none";
}
function goTo(d) { state.day = Math.max(0, Math.min(data.dates.length - 1, d)); render(); }
function stop() {
  if (state.timer) { clearInterval(state.timer); state.timer = null; playButton.textContent = "Play"; }
}
slider.addEventListener("input", function () { stop(); goTo(parseInt(slider.value, 10)); });
modelSelect.addEventListener("change", function () {
  state.model = parseInt(modelSelect.value, 10);
  syncRule();
  render();
});
viewSelect.addEventListener("change", function () { state.view = viewSelect.value; render(); });
ruleSelect.addEventListener("change", function () { state.rule = ruleSelect.value; render(); });
document.getElementById("drp-prev").addEventListener("click", function () { stop(); goTo(state.day - 1); });
document.getElementById("drp-next").addEventListener("click", function () { stop(); goTo(state.day + 1); });
document.getElementById("drp-fire").addEventListener("click", function () {
  stop();
  var next = fireDays.find(function (d) { return d > state.day; });
  goTo(next === undefined ? (fireDays.length ? fireDays[0] : 0) : next);
});
playButton.addEventListener("click", function () {
  if (state.timer) { stop(); return; }
  playButton.textContent = "Pause";
  state.timer = setInterval(function () {
    if (state.day >= data.dates.length - 1) { stop(); return; }
    goTo(state.day + 1);
  }, 350);
});
document.addEventListener("keydown", function (event) {
  var tag = (event.target && event.target.tagName) || "";
  if (tag === "SELECT" || tag === "INPUT" || tag === "TEXTAREA") return;
  if (event.key === "ArrowLeft") { stop(); goTo(state.day - 1); }
  if (event.key === "ArrowRight") { stop(); goTo(state.day + 1); }
});
render();
"""


def _daily_slider_element(payload: dict):
    """Folium element that draws the townships and the date slider panel from ``payload``."""
    from branca.element import MacroElement
    from jinja2 import Template

    class DailyRiskSlider(MacroElement):
        # CSS, JavaScript and data are passed as variables so the template engine never parses them.
        _template = Template(
            "{% macro header(this, kwargs) %}<style>{{ this.css }}</style>{% endmacro %}"
            "{% macro script(this, kwargs) %}(function () {\n"
            "var map = {{ this._parent.get_name() }};\n"
            "var data = {{ this.payload_json }};\n"
            "{{ this.js_code }}\n"
            "})();{% endmacro %}"
        )

        def __init__(self, payload_json: str):
            super().__init__()
            self._name = "DailyRiskSlider"
            self.payload_json = payload_json
            self.css = _DAILY_SLIDER_CSS
            self.js_code = _DAILY_SLIDER_JS

    # Escape "</" so the embedded data can never close the surrounding <script> tag.
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    return DailyRiskSlider(text)


def build_daily_risk_map(
    townships: gpd.GeoDataFrame,
    predictions: pd.DataFrame,
    *,
    split: str = VALIDATION_SPLIT,
    allow_test: bool = False,
    models: tuple[str, ...] = MAP_MODELS,
    study_trms: pd.Series | list[str] | None = None,
    top_k: int = DAILY_TOP_K,
    simplify_tolerance: float = 0.002,
):
    """Interactive map with a date slider over the validation or the locked test period.

    For each prediction date, townships are coloured by the prediction outcome or
    their risk percentile within that day for the chosen model, and townships with
    a wildfire reported the next day get a thick black outline. Returns the ``folium.Map``.
    """
    payload = daily_risk_payload(
        townships,
        predictions,
        split=split,
        allow_test=allow_test,
        models=models,
        study_trms=study_trms,
        top_k=top_k,
        simplify_tolerance=simplify_tolerance,
    )
    polygons = townships[pad_ats_trm(townships["TRM"]).isin(set(payload["trms"]))]
    fmap = _base_map(polygons)
    _daily_slider_element(payload).add_to(fmap)
    return fmap


def write_daily_risk_map(
    townships: gpd.GeoDataFrame,
    predictions: pd.DataFrame,
    dest: Path | None = None,
    **options,
) -> Path:
    """Save the daily slider map from ``build_daily_risk_map`` as HTML."""
    fmap = build_daily_risk_map(townships, predictions, **options)
    split = options.get("split", VALIDATION_SPLIT)
    dest = Path(dest) if dest is not None else _maps_dir() / f"{split}_daily_risk_map.html"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fmap.save(str(dest))
    return dest

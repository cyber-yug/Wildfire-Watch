from __future__ import annotations

from wildfirewatch.utils.paths import data_config, model_config, project_config


def validate_configs() -> list[str]:
    """Return a list of configuration problems. Empty means usable."""
    problems: list[str] = []
    project = project_config()
    data = data_config()
    model = model_config()
    for key in ("paths", "years", "crs", "fire_season"):
        if key not in project:
            problems.append(f"config/project.yaml missing '{key}'")
    wildfire = data.get("wildfire", {})
    for key in ("filename", "columns", "required_columns"):
        if key not in wildfire:
            problems.append(f"config/data.yaml wildfire missing '{key}'")
    columns = wildfire.get("columns", {})
    if columns.get("reported_date") != "REPORTED_DATE":
        problems.append("event date must map to REPORTED_DATE")
    if data.get("spatial_join", {}).get("nearest_assignment", False):
        problems.append("nearest township assignment must remain disabled")
    if model.get("target") != "reported_next_day":
        problems.append("model target must be reported_next_day")
    return problems

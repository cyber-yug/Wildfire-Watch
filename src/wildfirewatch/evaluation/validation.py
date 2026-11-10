from __future__ import annotations

import pandas as pd

from wildfirewatch.utils.paths import model_config


def temporal_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    cfg = model_config()["split"]
    frame = df.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    year = frame["date"].dt.year
    train = frame[year <= cfg["train_end_year"]]
    valid = frame[(year > cfg["train_end_year"]) & (year <= cfg["validation_end_year"])]
    test_mask = year >= cfg["test_start_year"]
    if "test_end_year" in cfg:
        test_mask = test_mask & (year <= cfg["test_end_year"])
    test = frame[test_mask]
    return {"train": train, "validation": valid, "test": test}


def assert_no_future_dates(train: pd.DataFrame, holdout: pd.DataFrame) -> None:
    if train.empty or holdout.empty:
        return
    if pd.to_datetime(train["date"]).max() >= pd.to_datetime(holdout["date"]).min():
        raise ValueError("Temporal split leaked: train dates overlap holdout dates.")

from __future__ import annotations

import pandas as pd

_INVALID = {"", "<NA>", "nan", "None", "NaN"}


def normalize_trm(values: pd.Series) -> pd.Series:
    """Return township IDs as nullable strings, with blanks converted to NA."""
    series = values.astype("string").str.strip()
    return series.mask(series.isin(_INVALID))


def pad_ats_trm(values: pd.Series, width: int = 6) -> pd.Series:
    """Restore leading zeros on numeric Alberta TRM codes (CSV integer/float round-trip)."""
    series = normalize_trm(values)
    series = series.str.replace(r"\.0+$", "", regex=True)
    numeric = series.str.fullmatch(r"\d+")
    padded = series.mask(numeric.fillna(False), series.str.zfill(width))
    return padded.astype("string")


def valid_trm_mask(values: pd.Series) -> pd.Series:
    return normalize_trm(values).notna()

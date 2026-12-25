"""Feature engineering on a per-config series (index = regular 5-min UTC grid).

Produces the columns the detectors and IsolationForest consume: deltas, rolling
robust stats, a rolling robust z-score, seasonal (hour/weekday) baseline +
residual z-score, and cyclical time encodings.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ROLL_WINDOW = 12  # 12 * 5min = 1 hour
_MAD_TO_STD = 1.4826


def _robust_z(values: pd.Series, med: pd.Series, mad: pd.Series) -> pd.Series:
    scale = (_MAD_TO_STD * mad).replace(0, np.nan)
    return (values - med) / scale


def seasonal_baseline(series: pd.DataFrame, by=("hour",)) -> pd.DataFrame:
    """Median + MAD of `available` grouped by the given time keys (hour, weekday)."""
    df = series.copy()
    df["hour"] = df.index.hour
    df["weekday"] = df.index.dayofweek
    grp = df.groupby(list(by))["available"]
    med = grp.median().rename("base_med")
    mad = grp.apply(lambda s: (s - s.median()).abs().median()).rename("base_mad")
    return pd.concat([med, mad], axis=1).reset_index()


def seasonal_residual_z(series: pd.DataFrame, by=("hour",)) -> pd.Series:
    """Signed robust z-score of each point vs its seasonal (hour/weekday) baseline.

    Positive = unusually high (spike), negative = unusually low (drop-for-time).
    """
    base = seasonal_baseline(series, by)
    df = series.copy()
    df["hour"] = df.index.hour
    df["weekday"] = df.index.dayofweek
    merged = (
        df.reset_index()
        .merge(base, on=list(by), how="left")
        .set_index("ts")
    )
    return _robust_z(
        df["available"], merged["base_med"], merged["base_mad"]
    ).rename("seasonal_z")


def add_features(series: pd.DataFrame, seasonal_by=("hour",)) -> pd.DataFrame:
    """Return the series frame enriched with engineered feature columns."""
    df = series.copy()
    v = df["available"]

    df["delta"] = v.diff()
    df["rel_change"] = df["delta"] / v.shift(1).replace(0, np.nan)

    med = v.rolling(ROLL_WINDOW, min_periods=3).median()
    mad = (v - med).abs().rolling(ROLL_WINDOW, min_periods=3).median()
    df["roll_med"] = med
    df["roll_mad"] = mad
    df["roll_mean"] = v.rolling(ROLL_WINDOW, min_periods=3).mean()
    df["roll_std"] = v.rolling(ROLL_WINDOW, min_periods=3).std()
    df["roll_z"] = _robust_z(v, med, mad)

    df["seasonal_z"] = seasonal_residual_z(series, seasonal_by)

    hour = df.index.hour
    df["hour"] = hour
    df["weekday"] = df.index.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return df


# Columns used as the IsolationForest feature matrix.
FEATURE_COLS = [
    "available",
    "delta",
    "rel_change",
    "roll_z",
    "roll_std",
    "seasonal_z",
    "hour_sin",
    "hour_cos",
]


def feature_matrix(featured: pd.DataFrame) -> pd.DataFrame:
    """Select + NaN-fill the model feature columns."""
    X = featured[FEATURE_COLS].copy()
    return X.fillna(0.0)


if __name__ == "__main__":
    from ml.dataset import load_all_series

    series = load_all_series()
    key = next(iter(series))
    f = add_features(series[key])
    print(f"features for {key}:")
    print(f[["available", "delta", "roll_z", "seasonal_z"]].tail(6).to_string())

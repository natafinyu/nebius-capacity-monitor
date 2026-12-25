"""Seasonal robust-z detector: flags values that are unusual for their time.

Compares each point to the median/MAD of the same hour-of-day (optionally
hour×weekday). Positive z -> unusually high (spike vs seasonal), negative z ->
unusually low for this time. Auto-disables until there are enough seasonal
cycles to form a baseline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.detectors.base import Detector, empty_result
from ml.features import seasonal_baseline

_MAD_TO_STD = 1.4826


class SeasonalZScore(Detector):
    name = "seasonal_z"
    emits = ("unusual_high", "unusual_low")

    def __init__(self, threshold: float = 3.5, by=("hour",), min_cycles: int = 2):
        self.threshold = threshold
        self.by = tuple(by)
        self.min_cycles = min_cycles

    def score(self, series: pd.DataFrame) -> pd.DataFrame:
        res = empty_result(series.index)
        # need at least min_cycles days of history for an hour-of-day baseline
        span_days = (series.index.max() - series.index.min()) / pd.Timedelta(days=1)
        if span_days < self.min_cycles:
            return res

        base = seasonal_baseline(series, self.by)
        df = series.copy()
        df["hour"] = df.index.hour
        df["weekday"] = df.index.dayofweek
        merged = df.reset_index().merge(base, on=list(self.by), how="left").set_index("ts")

        scale = (_MAD_TO_STD * merged["base_mad"]).replace(0, np.nan)
        z = (series["available"] - merged["base_med"]) / scale
        z = z.replace([np.inf, -np.inf], np.nan)

        res["score"] = z.abs().fillna(0.0)
        flag = (res["score"] >= self.threshold) & ~series["is_gap"]
        res["flag"] = flag
        res.loc[flag & (z > 0), "anomaly_type"] = "unusual_high"
        res.loc[flag & (z <= 0), "anomaly_type"] = "unusual_low"

        for ts in res.index[flag]:
            val = series.loc[ts, "available"]
            typ = merged.loc[ts, "base_med"]
            res.loc[ts, "reason"] = (
                f"available {val:.0f} vs typical {typ:.0f} "
                f"at {ts.hour:02d}:00 (z={z.loc[ts]:+.1f})"
            )
        return res

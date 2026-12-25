"""Sustained level-shift detector using ruptures (PELT changepoints).

Finds changepoints on the series, then keeps only those where the mean before
vs after shifts by a meaningful amount (relative to the series' own spread).
Flags the changepoint timestamp; the reason states the before/after levels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import ruptures as rpt

from ml.detectors.base import Detector, empty_result


class LevelShift(Detector):
    name = "level_shift"
    emits = ("level_shift",)

    def __init__(
        self,
        min_size: int = 12,          # >= 1 hour between changepoints
        penalty: float = 3.0,
        min_shift_frac: float = 0.3,  # >=30% change in level to count
        min_points: int = 36,
    ):
        self.min_size = min_size
        self.penalty = penalty
        self.min_shift_frac = min_shift_frac
        self.min_points = min_points

    def score(self, series: pd.DataFrame) -> pd.DataFrame:
        res = empty_result(series.index)
        v = series["available"].astype(float).ffill().fillna(0.0)
        n = len(v)
        if n < self.min_points:
            return res

        # normalize so the l2 penalty is scale-free across heterogeneous configs
        sd = v.std()
        if sd == 0:
            return res  # perfectly flat -> no shifts
        x = (v.values - v.mean()) / sd

        algo = rpt.Pelt(model="l2", min_size=self.min_size).fit(x)
        bkps = algo.predict(pen=self.penalty)  # indices, last one == n

        denom = max(abs(v.mean()), 1.0)
        for b in bkps[:-1]:
            before = v.iloc[max(0, b - self.min_size) : b]
            after = v.iloc[b : b + self.min_size]
            if before.empty or after.empty:
                continue
            m0, m1 = before.mean(), after.mean()
            shift_frac = abs(m1 - m0) / denom
            if shift_frac < self.min_shift_frac:
                continue
            ts = series.index[b]
            res.loc[ts, "score"] = shift_frac
            res.loc[ts, "flag"] = True
            res.loc[ts, "anomaly_type"] = "level_shift"
            direction = "up" if m1 > m0 else "down"
            res.loc[ts, "reason"] = (
                f"level shifted {direction}: ~{m0:.0f} → ~{m1:.0f} "
                f"({shift_frac * 100:.0f}%)"
            )
        return res

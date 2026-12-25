"""Sudden-drop / preemption detector.

Compares each point to the median of the trailing window (excluding the current
point). Flags a drop when the value falls by more than `min_drop_frac` of that
recent level, provided the recent level was meaningful (>= `min_level`). Points
that crash to ~0 from a healthy level are tagged as preemption in the reason.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.detectors.base import Detector, empty_result


class DropDetector(Detector):
    name = "drop"
    emits = ("drop",)

    def __init__(
        self,
        window: int = 12,
        min_drop_frac: float = 0.5,
        min_level: float = 3.0,
    ):
        self.window = window
        self.min_drop_frac = min_drop_frac
        self.min_level = min_level

    def score(self, series: pd.DataFrame) -> pd.DataFrame:
        res = empty_result(series.index)
        v = series["available"].astype(float)

        # trailing median of the PRIOR window (shift(1) excludes current point)
        prior = v.shift(1).rolling(self.window, min_periods=3).median()
        drop_frac = (prior - v) / prior.replace(0, np.nan)
        drop_frac = drop_frac.clip(lower=0).replace([np.inf, -np.inf], np.nan)

        res["score"] = drop_frac.fillna(0.0)
        flag = (
            (drop_frac >= self.min_drop_frac)
            & (prior >= self.min_level)
            & ~series["is_gap"]
        )
        res["flag"] = flag
        res.loc[flag, "anomaly_type"] = "drop"

        for ts in res.index[flag]:
            cur = v.loc[ts]
            base = prior.loc[ts]
            pct = 100.0 * drop_frac.loc[ts]
            kind = "preempted to" if cur <= max(1.0, 0.05 * base) else "dropped to"
            res.loc[ts, "reason"] = (
                f"{kind} {cur:.0f} from recent ~{base:.0f} (−{pct:.0f}%)"
            )
        return res

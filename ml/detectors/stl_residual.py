"""STL residual detector (ML/statistical): daily-seasonal decomposition.

Decomposes the series into trend + daily seasonal + residual (statsmodels STL),
then flags points whose residual is a large robust-z outlier. Needs at least two
full daily cycles, so it gates itself on series length.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

from ml.detectors.base import Detector, empty_result

_MAD_TO_STD = 1.4826
PERIOD = 288  # 5-min steps per day (24*60/5)


class STLResidual(Detector):
    name = "stl_residual"
    emits = ("unusual_high", "unusual_low")

    def __init__(self, threshold: float = 4.0, period: int = PERIOD):
        self.threshold = threshold
        self.period = period

    def score(self, series: pd.DataFrame) -> pd.DataFrame:
        res = empty_result(series.index)
        v = series["available"].astype(float).ffill().fillna(0.0)
        if len(v) < 2 * self.period + 1 or v.std() == 0:
            return res  # not enough cycles, or perfectly flat

        stl = STL(v.values, period=self.period, robust=True).fit()
        resid = pd.Series(stl.resid, index=series.index)

        med = resid.median()
        mad = (resid - med).abs().median()
        scale = _MAD_TO_STD * mad if mad > 0 else resid.std()
        if not scale or np.isnan(scale):
            return res
        z = (resid - med) / scale

        res["score"] = z.abs().fillna(0.0)
        flag = (res["score"] >= self.threshold) & ~series["is_gap"]
        res["flag"] = flag
        res.loc[flag & (z > 0), "anomaly_type"] = "unusual_high"
        res.loc[flag & (z <= 0), "anomaly_type"] = "unusual_low"
        for ts in res.index[flag]:
            res.loc[ts, "reason"] = (
                f"STL residual outlier at available {series.loc[ts, 'available']:.0f} "
                f"(resid z={z.loc[ts]:+.1f})"
            )
        return res

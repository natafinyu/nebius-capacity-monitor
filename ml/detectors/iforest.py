"""IsolationForest detector (ML) over the engineered feature matrix.

Unsupervised multivariate outlier detection. The anomaly type for each flagged
point is inferred from its dominant signal (drop / spike / unusual-for-time), so
it slots into the same taxonomy as the statistical detectors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from ml.detectors.base import Detector, empty_result
from ml.features import add_features, feature_matrix


class IForest(Detector):
    name = "iforest"
    emits = ("drop", "spike", "unusual_high", "unusual_low")

    def __init__(
        self,
        contamination: float = 0.02,
        n_estimators: int = 200,
        min_points: int = 48,
        random_state: int = 42,
    ):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.min_points = min_points
        self.random_state = random_state

    def _infer_type(self, row) -> str:
        rc = row.get("rel_change")
        if pd.notna(rc) and rc <= -0.4:
            return "drop"
        if pd.notna(rc) and rc >= 0.4:
            return "spike"
        sz = row.get("seasonal_z")
        return "unusual_high" if (pd.notna(sz) and sz >= 0) else "unusual_low"

    def score(self, series: pd.DataFrame) -> pd.DataFrame:
        res = empty_result(series.index)
        if (~series["is_gap"]).sum() < self.min_points:
            return res

        featured = add_features(series)
        X = feature_matrix(featured)

        model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
        )
        model.fit(X)
        # higher = more anomalous
        raw = -model.score_samples(X)
        pred = model.predict(X)  # -1 anomaly, 1 normal

        res["score"] = pd.Series(raw, index=series.index)
        flag = pd.Series(pred == -1, index=series.index) & ~series["is_gap"]
        res["flag"] = flag

        for ts in res.index[flag]:
            row = featured.loc[ts]
            atype = self._infer_type(row)
            res.loc[ts, "anomaly_type"] = atype
            res.loc[ts, "reason"] = (
                f"multivariate outlier (available {series.loc[ts, 'available']:.0f}, "
                f"Δ={row['delta']:+.0f}, seasonal_z={row['seasonal_z']:+.1f})"
            )
        return res

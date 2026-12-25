"""Common detector interface.

A detector consumes a per-config series frame (index = regular 5-min UTC grid,
with an `available` column and `is_gap` flag) and returns a result frame on the
same index with columns:

    score          float   higher = more anomalous
    flag           bool    True where an anomaly is asserted
    anomaly_type   str     one of ANOMALY_TYPES ("" where not flagged)
    reason         str     human-readable explanation ("" where not flagged)

Designed to be reusable in a future streaming loop: `score()` is pure and takes
the history it needs as input.
"""
from __future__ import annotations

import pandas as pd

ANOMALY_TYPES = {
    "drop",          # sudden drop / preemption
    "unusual_low",   # unusually low for this time of day/week
    "unusual_high",  # unusually high for this time (spike vs seasonal)
    "spike",         # sudden jump up
    "level_shift",   # sustained regime change
}


def empty_result(index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "score": 0.0,
            "flag": False,
            "anomaly_type": "",
            "reason": "",
        },
        index=index,
    )


class Detector:
    name = "base"
    #: anomaly types this detector can emit (for reporting)
    emits: tuple[str, ...] = ()

    def score(self, series: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

"""Run a set of detectors and combine them into a consensus view.

Per-detector scores are rank-normalized to [0, 1] and averaged into a consensus
score. A point is flagged when at least `min_votes` detectors flag it; its
anomaly_type/reason are taken from the flagging detector with the highest
normalized score (the most confident explanation).
"""
from __future__ import annotations

import pandas as pd

from ml.detectors.drop_detector import DropDetector
from ml.detectors.iforest import IForest
from ml.detectors.level_shift import LevelShift
from ml.detectors.seasonal_zscore import SeasonalZScore
from ml.detectors.stl_residual import STLResidual


def default_detectors() -> list:
    return [
        SeasonalZScore(),
        DropDetector(),
        LevelShift(),
        IForest(),
        STLResidual(),
    ]


def _normalize(s: pd.Series) -> pd.Series:
    rng = s.max() - s.min()
    return (s - s.min()) / rng if rng > 0 else s * 0.0


def run_detectors(series: pd.DataFrame, detectors=None) -> dict[str, pd.DataFrame]:
    detectors = detectors or default_detectors()
    return {d.name: d.score(series) for d in detectors}


def ensemble(series: pd.DataFrame, detectors=None, min_votes: int = 1) -> pd.DataFrame:
    results = run_detectors(series, detectors)
    idx = series.index

    out = pd.DataFrame(index=idx)
    out["available"] = series["available"]

    norm = {name: _normalize(r["score"]) for name, r in results.items()}
    flags = {name: r["flag"] for name, r in results.items()}

    out["consensus"] = pd.DataFrame(norm).mean(axis=1)
    out["votes"] = pd.DataFrame(flags).sum(axis=1)
    out["flag"] = out["votes"] >= min_votes
    out["anomaly_type"] = ""
    out["reason"] = ""
    out["detectors"] = ""

    for ts in out.index[out["flag"]]:
        firing = [n for n in results if flags[n].loc[ts]]
        out.at[ts, "detectors"] = ",".join(firing)
        # pick the most confident flagging detector by normalized score
        best = max(firing, key=lambda n: norm[n].loc[ts])
        out.at[ts, "anomaly_type"] = results[best].loc[ts, "anomaly_type"]
        out.at[ts, "reason"] = f"[{best}] {results[best].loc[ts, 'reason']}"
    return out


if __name__ == "__main__":
    import warnings

    warnings.filterwarnings("ignore")
    from ml.dataset import load_series

    s = load_series(
        "gpu-b200-sxm", "us-central1", "us-central1-b", "1gpu-20vcpu-224gb"
    )
    e = ensemble(s, min_votes=2)
    fired = e[e["flag"]]
    print(f"{len(fired)} consensus flags (>=2 votes) of {len(e)} points")
    print(fired[["available", "votes", "anomaly_type", "reason"]].head(10).to_string())

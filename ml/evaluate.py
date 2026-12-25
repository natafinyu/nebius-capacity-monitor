"""Evaluation harness for the anomaly detectors.

Because we have no ground-truth labels, we measure detector quality by
**injecting known anomalies** into synthetic clean series (with a realistic
daily seasonal pattern) and scoring detections against the known positions.
Metrics are matched with a small tolerance window (anomalies may be flagged a
step early/late). Also provides a rolling (expanding-window) backtest to
simulate online use without look-ahead leakage.

Run: python -m ml.evaluate
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.metrics import average_precision_score  # noqa: E402

from ml.detectors.drop_detector import DropDetector  # noqa: E402
from ml.detectors.iforest import IForest  # noqa: E402
from ml.detectors.level_shift import LevelShift  # noqa: E402
from ml.detectors.seasonal_zscore import SeasonalZScore  # noqa: E402
from ml.detectors.stl_residual import STLResidual  # noqa: E402

PERIOD = 288  # 5-min steps per day
TOL = 2       # match tolerance in steps (±10 min)

# Which detectors we expect to be responsible for each injected anomaly type.
TARGETS = {
    "drop": {"drop", "iforest"},
    "spike": {"seasonal_z", "iforest", "stl_residual"},
    "level_shift": {"level_shift"},
    "unusual_low": {"seasonal_z", "stl_residual", "iforest"},
    "unusual_high": {"seasonal_z", "stl_residual", "iforest"},
}


# ---------------------------------------------------------------- synthetic data
def make_synthetic(
    n_days: int = 7, base: float = 60.0, amp: float = 20.0, noise: float = 3.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Clean series: daily sinusoid + noise, on a 5-min grid."""
    rng = np.random.default_rng(seed)
    n = n_days * PERIOD
    idx = pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC")
    t = np.arange(n)
    daily = amp * np.sin(2 * np.pi * t / PERIOD - np.pi / 2)  # low overnight
    vals = np.clip(np.round(base + daily + rng.normal(0, noise, n)), 0, None)
    df = pd.DataFrame({"available": vals.astype(float)}, index=idx)
    df.index.name = "ts"
    df["is_gap"] = False
    return df


def _col(df):
    return df.columns.get_loc("available")


def inject(df: pd.DataFrame, kind: str, rng) -> np.ndarray:
    """Inject one anomaly of `kind`; return a boolean label mask."""
    n = len(df)
    c = _col(df)
    mask = np.zeros(n, bool)
    lo, hi = PERIOD, n - PERIOD  # keep away from warmup / tail

    if kind == "drop":
        i, dur = int(rng.integers(lo, hi)), int(rng.integers(1, 4))
        df.iloc[i : i + dur, c] = 0
        mask[i : i + dur] = True
    elif kind == "spike":
        i = int(rng.integers(lo, hi))
        df.iloc[i, c] *= rng.uniform(2.5, 4.0)
        mask[i] = True
    elif kind == "level_shift":
        i = int(rng.integers(lo, hi))
        seg = int(rng.integers(PERIOD // 2, PERIOD))
        factor = rng.choice([0.4, 0.5, 1.6, 1.8])
        df.iloc[i : i + seg, c] *= factor
        mask[i] = True  # the changepoint
    elif kind == "unusual_low":
        # low value placed at a normally-high hour (midday)
        highs = [j for j in range(lo, hi) if df.index[j].hour in (11, 12, 13)]
        i = int(rng.choice(highs))
        df.iloc[i, c] = rng.uniform(0, 3)
        mask[i] = True
    elif kind == "unusual_high":
        lows = [j for j in range(lo, hi) if df.index[j].hour in (0, 1, 2, 3)]
        i = int(rng.choice(lows))
        df.iloc[i, c] = df["available"].max() * rng.uniform(1.2, 1.6)
        mask[i] = True
    else:
        raise ValueError(kind)

    df["available"] = df["available"].clip(lower=0).round()
    return mask


# ---------------------------------------------------------------- metrics
def _dilate(mask: np.ndarray, tol: int) -> np.ndarray:
    s = pd.Series(mask.astype(int))
    return (s.rolling(2 * tol + 1, center=True, min_periods=1).max() > 0).to_numpy()


def matched_metrics(flags: np.ndarray, labels: np.ndarray, scores: np.ndarray, tol=TOL):
    label_dil = _dilate(labels, tol)
    flag_dil = _dilate(flags, tol)
    tp = int((flags & label_dil).sum())
    fp = int((flags & ~label_dil).sum())
    covered = int((labels & flag_dil).sum())
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    recall = covered / labels.sum() if labels.sum() else np.nan
    try:
        ap = average_precision_score(label_dil.astype(int), scores)
    except ValueError:
        ap = np.nan
    return precision, recall, ap


# ---------------------------------------------------------------- evaluation
def _detectors():
    return [SeasonalZScore(), DropDetector(), LevelShift(), IForest(), STLResidual()]


def run_evaluation(n_trials: int = 12) -> pd.DataFrame:
    rows = []
    for kind in TARGETS:
        for trial in range(n_trials):
            base_df = make_synthetic(seed=trial)
            rng = np.random.default_rng(1000 + trial)
            dirty = base_df.copy()
            labels = inject(dirty, kind, rng)
            for det in _detectors():
                r = det.score(dirty)
                p, rec, ap = matched_metrics(
                    r["flag"].to_numpy(), labels, r["score"].to_numpy()
                )
                rows.append(
                    {
                        "anomaly_type": kind,
                        "detector": det.name,
                        "targeted": det.name in TARGETS[kind],
                        "precision": p,
                        "recall": rec,
                        "ap": ap,
                    }
                )
    df = pd.DataFrame(rows)
    return (
        df.groupby(["anomaly_type", "detector", "targeted"], as_index=False)[
            ["precision", "recall", "ap"]
        ]
        .mean()
        .sort_values(["anomaly_type", "recall"], ascending=[True, False])
    )


def backtest(detector, series: pd.DataFrame, warmup: int = PERIOD, step: int = 12):
    """Expanding-window replay: score only using data up to each point (no leakage).

    Returns the newest-point flag at each evaluated step. Coarse `step` keeps it
    cheap; set step=1 for full resolution.
    """
    out = []
    for end in range(warmup, len(series), step):
        window = series.iloc[:end]
        r = detector.score(window)
        ts = window.index[-1]
        out.append((ts, bool(r["flag"].iloc[-1]), float(r["score"].iloc[-1])))
    return pd.DataFrame(out, columns=["ts", "flag", "score"]).set_index("ts")


if __name__ == "__main__":
    summary = run_evaluation()
    print("=== Synthetic-injection evaluation (mean over trials) ===\n")
    for kind in TARGETS:
        sub = summary[summary["anomaly_type"] == kind]
        print(f"[{kind}]  (targeted detectors: {', '.join(sorted(TARGETS[kind]))})")
        for r in sub.itertuples(index=False):
            star = "*" if r.targeted else " "
            print(
                f"  {star} {r.detector:13s} "
                f"P={r.precision:5.2f} R={r.recall:5.2f} AP={r.ap:5.2f}"
            )
        print()

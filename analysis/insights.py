"""Automatic trend/seasonality insights for preemptible ("spot") behaviour.

Surfaces consistent, human-readable patterns like "eu-north1 spot count is 22%
lower on weekends" or "b300-sxm availability is trending up ~6/day", with a
significance test behind each one so we don't report noise.

Method (deliberately conservative for a short history):
  * Work on *genuine* readings (deduped, non-STALE — see query.fresh_timeseries),
    then aggregate each config to a **daily mean** and sum across the configs in a
    segment. Days are ~independent samples, which sidesteps the heavy 5-min
    autocorrelation that would make naive p-values far too small.
  * Weekend / day-of-week / time-of-day effects: Mann-Whitney U (non-parametric)
    of the bucket's daily values vs the rest; effect = relative mean difference.
  * Trend: linear regression of the daily segment total on day index.
  * All raw p-values get one Benjamini-Hochberg FDR correction; we surface a
    pattern only if it is both statistically significant AND materially large.

Segments: overall, per-region, per-platform, per-region×platform.

CLI:
    python -m analysis.insights [--tz Asia/Jerusalem] [--min-effect 0.15]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats

from analysis.query import DATA_GLOB, _has_data, fresh_timeseries

_BLOCKS = {0: "00:00–06:00", 6: "06:00–12:00", 12: "12:00–18:00", 18: "18:00–24:00"}
_MIN_DAYS = 8            # need at least this many days of history to say anything
_MIN_BUCKET = 3          # min days in a bucket (e.g. weekend days) to test it


def _bh(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR-adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = p.argsort()
    ranked = p[order] * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(adj, 0, 1)
    return out


def _prep(glob: str, tz: str) -> pd.DataFrame:
    """Deduped preemptible readings with local calendar fields and per-config,
    per-day (and per-day-hour) mean availability already reduced."""
    df = fresh_timeseries("preemptible", glob, drop_stale=True)
    if df.empty:
        return df
    df = df.copy()
    df["available"] = df["available"].fillna(0)
    local = pd.to_datetime(df["snapshot_ts"], utc=True).dt.tz_convert(tz)
    df["day"] = local.dt.normalize()
    df["weekday"] = local.dt.day_name()
    df["hour"] = local.dt.hour
    df["is_weekend"] = local.dt.weekday >= 5
    return df


_SCOPES = {
    "overall": lambda d: pd.Series("all preemptible", index=d.index),
    "region": lambda d: d["region"],
    "platform": lambda d: d["platform"],
    "region×platform": lambda d: d["region"] + " · " + d["platform"],
}


def _seg_daily(df: pd.DataFrame, scope: str) -> pd.DataFrame:
    """Segment spot count per day = Σ over configs of (config's daily-mean avail)."""
    d = df.copy()
    d["segment"] = _SCOPES[scope](d)
    cfg_day = (
        d.groupby(["segment", "region", "fabric", "platform", "preset_name", "day"],
                  dropna=False)["available"].mean().reset_index()
    )
    seg = cfg_day.groupby(["segment", "day"], dropna=False)["available"].sum()
    seg = seg.reset_index().rename(columns={"available": "value"})
    wk = df[["day", "weekday", "is_weekend"]].drop_duplicates("day")
    return seg.merge(wk, on="day", how="left")


def _seg_daily_hour(df: pd.DataFrame, scope: str) -> pd.DataFrame:
    """Segment spot count per (day, hour) for time-of-day effects."""
    d = df.copy()
    d["segment"] = _SCOPES[scope](d)
    cfg = (
        d.groupby(["segment", "region", "fabric", "platform", "preset_name",
                   "day", "hour"], dropna=False)["available"].mean().reset_index()
    )
    seg = cfg.groupby(["segment", "day", "hour"], dropna=False)["available"].sum()
    return seg.reset_index().rename(columns={"available": "value"})


def _mwu(group: np.ndarray, rest: np.ndarray):
    """Mann-Whitney U two-sided; returns (p, relative_effect, mean_g, mean_rest)."""
    if len(group) < _MIN_BUCKET or len(rest) < _MIN_BUCKET:
        return None
    mg, mr = float(np.mean(group)), float(np.mean(rest))
    if mr == 0:
        return None
    try:
        _, p = stats.mannwhitneyu(group, rest, alternative="two-sided")
    except ValueError:
        return None
    return p, (mg - mr) / mr, mg, mr


def _collect(df: pd.DataFrame, tz: str) -> list[dict]:
    rows: list[dict] = []
    ndays = df["day"].nunique()
    for scope in _SCOPES:
        daily = _seg_daily(df, scope)
        dayhour = _seg_daily_hour(df, scope)
        for seg, g in daily.groupby("segment"):
            if g["day"].nunique() < _MIN_DAYS or g["value"].mean() == 0:
                continue
            # --- weekend vs weekday ---
            r = _mwu(g[g["is_weekend"]]["value"].values,
                     g[~g["is_weekend"]]["value"].values)
            if r:
                p, eff, mg, mr = r
                rows.append(dict(scope=scope, segment=seg, dimension="weekend",
                                 detail="weekend", p=p, effect=eff, grp=mg, base=mr,
                                 n=int((g["is_weekend"]).sum()), tz=tz))
            # --- day of week (weak: few samples/day) ---
            for wd, sub in g.groupby("weekday"):
                r = _mwu(sub["value"].values, g[g["weekday"] != wd]["value"].values)
                if r:
                    p, eff, mg, mr = r
                    rows.append(dict(scope=scope, segment=seg, dimension="dayofweek",
                                     detail=wd, p=p, effect=eff, grp=mg, base=mr,
                                     n=int(sub["day"].nunique()), tz=tz, weak=True))
            # --- trend over the window ---
            gd = g.sort_values("day")
            if gd["day"].nunique() >= _MIN_DAYS:
                x = (gd["day"] - gd["day"].min()).dt.days.values.astype(float)
                y = gd["value"].values
                lr = stats.linregress(x, y)
                mean_v = float(np.mean(y))
                if mean_v > 0 and not np.isnan(lr.pvalue):
                    rows.append(dict(scope=scope, segment=seg, dimension="trend",
                                     detail="trend", p=float(lr.pvalue),
                                     effect=lr.slope * (x.max()) / mean_v,
                                     grp=lr.slope, base=mean_v, n=int(len(x)), tz=tz))
        # --- time of day (6h blocks) ---
        if not dayhour.empty:
            dayhour = dayhour.assign(block=(dayhour["hour"] // 6) * 6)
            for seg, g in dayhour.groupby("segment"):
                if g["day"].nunique() < _MIN_DAYS:
                    continue
                per = g.groupby(["block", "day"])["value"].mean().reset_index()
                for blk, sub in per.groupby("block"):
                    r = _mwu(sub["value"].values,
                             per[per["block"] != blk]["value"].values)
                    if r:
                        p, eff, mg, mr = r
                        rows.append(dict(scope=scope, segment=seg,
                                         dimension="timeofday", detail=_BLOCKS[blk],
                                         p=p, effect=eff, grp=mg, base=mr,
                                         n=int(sub["day"].nunique()), tz=tz))
    return rows


def _confidence(p_adj: float, weak: bool) -> str:
    if weak:
        return "low"
    if p_adj < 0.01:
        return "high"
    if p_adj < 0.05:
        return "medium"
    return "low"


def _sentence(r: pd.Series) -> str:
    seg, eff = r["segment"], r["effect"]
    d = "lower" if eff < 0 else "higher"
    if r["dimension"] == "weekend":
        return (f"{seg}: preemptible spot count is {abs(eff):.0%} {d} on weekends "
                f"(avg {r['grp']:.0f} vs {r['base']:.0f} VMs).")
    if r["dimension"] == "dayofweek":
        return (f"{seg}: {r['detail']}s run {abs(eff):.0%} {d} than other days "
                f"(avg {r['grp']:.0f} vs {r['base']:.0f} VMs; low confidence — "
                f"{r['n']} observed).")
    if r["dimension"] == "timeofday":
        return (f"{seg}: availability is {abs(eff):.0%} {d} during {r['detail']} "
                f"{r['tz']} (avg {r['grp']:.0f} vs {r['base']:.0f} VMs).")
    if r["dimension"] == "trend":
        ud = "down" if r["grp"] < 0 else "up"
        return (f"{seg}: preemptible availability is trending {ud} "
                f"~{r['grp']:+.1f} VMs/day ({eff:+.0%} over the window).")
    return seg


def spot_insights(
    glob: str = DATA_GLOB,
    tz: str = "UTC",
    min_effect: float = 0.15,
    max_p: float = 0.05,
    include_low: bool = False,
) -> pd.DataFrame:
    """Ranked table of significant preemptible trend/seasonality patterns."""
    if not _has_data(glob):
        return pd.DataFrame()
    df = _prep(glob, tz)
    if df.empty or df["day"].nunique() < _MIN_DAYS:
        return pd.DataFrame()
    rows = _collect(df, tz)
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out["weak"] = out.get("weak", False)
    out["weak"] = out["weak"].fillna(False)
    out["p_adj"] = _bh(out["p"].values)
    out["confidence"] = [
        _confidence(pa, w) for pa, w in zip(out["p_adj"], out["weak"])
    ]
    out = out[out["effect"].abs() >= min_effect]
    keep = out["p_adj"] <= (0.15 if include_low else max_p)
    out = out[keep]
    if out.empty:
        return out
    out["insight"] = out.apply(_sentence, axis=1)
    out["abs_effect"] = out["effect"].abs()
    conf_rank = {"high": 0, "medium": 1, "low": 2}
    out["_c"] = out["confidence"].map(conf_rank)
    out = out.sort_values(["_c", "abs_effect"], ascending=[True, False])
    cols = ["confidence", "insight", "scope", "segment", "dimension", "detail",
            "effect", "p_adj", "n"]
    return out[cols].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Preemptible trend/seasonality insights")
    ap.add_argument("--glob", default=DATA_GLOB)
    ap.add_argument("--tz", default="UTC")
    ap.add_argument("--min-effect", type=float, default=0.15)
    ap.add_argument("--include-low", action="store_true")
    args = ap.parse_args()
    df = spot_insights(args.glob, args.tz, args.min_effect, include_low=args.include_low)
    if df.empty:
        print("(no significant patterns — need more history or looser thresholds)")
        return
    for _, r in df.iterrows():
        print(f"[{r['confidence']:>6}] {r['insight']}  (p_adj={r['p_adj']:.3f})")


if __name__ == "__main__":
    main()

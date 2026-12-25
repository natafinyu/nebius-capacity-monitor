"""Load the parquet capacity data into clean, regular per-config time series.

Each config (platform·region·fabric·preset) becomes a Series on a fixed 5-min
grid: snapshots are rounded to the grid, missing steps are reindexed in, short
gaps (<= ffill_limit steps) are forward-filled, and a boolean `is_gap` marks
where data was actually missing.
"""
from __future__ import annotations

import duckdb
import pandas as pd

from analysis.query import DATA_GLOB, _has_data, _read, timeseries

FREQ = "5min"
STEP_MIN = 5


def _fabric_is_null(fabric) -> bool:
    return fabric is None or (isinstance(fabric, float) and pd.isna(fabric))


def config_key(platform, region, fabric, preset_name) -> str:
    fab = "—" if _fabric_is_null(fabric) else fabric
    return f"{platform} | {region} | {fab} | {preset_name}"


def list_configs(vm_type: str = "preemptible", glob: str = DATA_GLOB) -> pd.DataFrame:
    """Distinct configs present for a vm_type."""
    if not _has_data(glob):
        return pd.DataFrame()
    return duckdb.sql(
        f"""
        SELECT DISTINCT platform, region, fabric, preset_name
        FROM {_read(glob)}
        WHERE vm_type = '{vm_type}'
        ORDER BY platform, region, fabric, preset_name
        """
    ).df()


def _to_grid(
    d: pd.DataFrame,
    ffill_limit: int,
    dedupe_readings: bool = False,
    drop_stale: bool = False,
) -> pd.DataFrame:
    """Turn rows with snapshot_ts + available into a regular 5-min grid frame.

    We keep the fixed 5-min grid (seasonal detectors hardcode a daily period on
    it), so instead of resampling we mark non-fresh points as `is_gap`. The API
    refreshes each metric only every ~15-25 min while we poll every 5 min, so
    without this a genuine reading is repeated ~4-5x; the detectors would see an
    artificially stable run and then flag the real change. `is_gap` is exactly
    the signal detectors use to skip a point (`& ~is_gap`), so marking stale
    repeats as gaps stops them being flagged/fitted as independent observations.
    The `available` value is still forward-filled for series continuity.

    - dedupe_readings: mark a slot as gap unless it carries a *new* effective_at.
    - drop_stale: mark a slot as gap if the API tagged it data_state='STALE'.
    With both False, behaviour is identical to before (is_gap == missing poll).
    """
    ts = pd.to_datetime(d["snapshot_ts"], utc=True).dt.round(FREQ)
    d = d.assign(ts=ts).set_index("ts").sort_index()
    d = d[~d.index.duplicated(keep="last")]

    fresh = pd.Series(True, index=d.index)
    if drop_stale and "data_state" in d.columns:
        fresh &= d["data_state"].ne("STALE")
    if dedupe_readings and "effective_at" in d.columns:
        eff = pd.to_datetime(d["effective_at"], utc=True)
        fresh &= eff.ne(eff.shift())  # only the first slot of each new reading

    full = pd.date_range(d.index.min(), d.index.max(), freq=FREQ, tz="UTC")
    out = pd.DataFrame(index=full)
    out.index.name = "ts"
    out["available_raw"] = d["available"].reindex(full)
    present = out["available_raw"].notna()
    fresh_grid = fresh.reindex(full, fill_value=False)
    # a real observation must be both present (poll landed) and fresh (new reading)
    out["is_gap"] = ~(present & fresh_grid)
    out["available"] = out["available_raw"].ffill(limit=ffill_limit)
    return out


def _window_filter(df: pd.DataFrame, window_days: float | None) -> pd.DataFrame:
    if not window_days:
        return df
    ts = pd.to_datetime(df["snapshot_ts"], utc=True)
    cutoff = ts.max() - pd.Timedelta(days=window_days)
    return df[ts >= cutoff]


def load_series(
    platform: str,
    region: str,
    fabric,
    preset_name: str,
    vm_type: str = "preemptible",
    glob: str = DATA_GLOB,
    ffill_limit: int = 2,
    window_days: float | None = None,
    dedupe_readings: bool = False,
    drop_stale: bool = False,
) -> pd.DataFrame:
    """Return a per-config frame indexed by a regular 5-min UTC grid.

    Columns: available_raw (reindexed, NaN on missing), available (short gaps
    forward-filled), is_gap (True where the snapshot was missing, or — with
    dedupe_readings/drop_stale — not a fresh observation).
    """
    df = timeseries(vm_type, glob)
    if df.empty:
        return pd.DataFrame()

    mask = (
        (df["platform"] == platform)
        & (df["region"] == region)
        & (df["preset_name"] == preset_name)
    )
    mask &= df["fabric"].isna() if _fabric_is_null(fabric) else (df["fabric"] == fabric)
    d = _window_filter(df[mask], window_days)
    if d.empty:
        return pd.DataFrame()
    return _to_grid(d, ffill_limit, dedupe_readings, drop_stale)


def load_all_series(
    vm_type: str = "preemptible",
    glob: str = DATA_GLOB,
    ffill_limit: int = 2,
    min_points: int = 12,
    window_days: float | None = None,
    dedupe_readings: bool = False,
    drop_stale: bool = False,
) -> dict[str, pd.DataFrame]:
    """Load every config's series, keyed by config_key. Reads the dataset once
    and groups in-memory (efficient for repeated live scoring). Skips series
    shorter than `min_points` usable (non-gap) points."""
    df = timeseries(vm_type, glob)
    if df.empty:
        return {}
    df = _window_filter(df, window_days)

    out: dict[str, pd.DataFrame] = {}
    grouped = df.groupby(
        ["platform", "region", "fabric", "preset_name"], dropna=False
    )
    for (platform, region, fabric, preset_name), d in grouped:
        s = _to_grid(d, ffill_limit, dedupe_readings, drop_stale)
        if s.empty or (~s["is_gap"]).sum() < min_points:
            continue
        s.attrs.update(
            platform=platform, region=region, fabric=fabric, preset_name=preset_name
        )
        out[config_key(platform, region, fabric, preset_name)] = s
    return out


if __name__ == "__main__":
    all_series = load_all_series()
    print(f"loaded {len(all_series)} config series")
    for key, s in list(all_series.items())[:5]:
        gaps = int(s["is_gap"].sum())
        print(
            f"  {key:60s} points={len(s):4d} gaps={gaps:3d} "
            f"min={s['available'].min():.0f} max={s['available'].max():.0f}"
        )

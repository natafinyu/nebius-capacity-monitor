"""DuckDB queries over the parquet capacity dataset.

Run directly for a quick summary:
    python -m analysis.query latest
    python -m analysis.query windows          # preemptible availability windows
    python -m analysis.query longevity        # preemptible longevity summary
"""
import argparse
import os

import duckdb
import pandas as pd

DATA_GLOB = os.environ.get("DATA_GLOB", "data/gpu_capacity/**/*.parquet")
ANOMALY_GLOB = os.environ.get("ANOMALY_GLOB", "data/anomalies/**/*.parquet")

_EMPTY = pd.DataFrame()


def _read(glob: str) -> str:
    """Return a DuckDB table expression, or raise if no files match."""
    return f"read_parquet('{glob}', union_by_name=true)"


def _has_data(glob: str) -> bool:
    try:
        duckdb.sql(f"SELECT 1 FROM {_read(glob)} LIMIT 1").fetchone()
        return True
    except duckdb.Error:
        return False


def latest_snapshot(glob: str = DATA_GLOB) -> pd.DataFrame:
    """Most recent row per (config, vm_type) — reproduces the live dashboard."""
    if not _has_data(glob):
        return _EMPTY.copy()
    return duckdb.sql(
        f"""
        SELECT * EXCLUDE (rn) FROM (
            SELECT *, row_number() OVER (
                PARTITION BY region, fabric, platform, preset_name, vm_type
                ORDER BY snapshot_ts DESC
            ) AS rn
            FROM {_read(glob)}
        )
        WHERE rn = 1
        ORDER BY platform, region, fabric, preset_name, vm_type
        """
    ).df()


def read_anomalies(glob: str = ANOMALY_GLOB) -> pd.DataFrame:
    """All persisted anomaly flags, newest first (empty if none yet)."""
    if not _has_data(glob):
        return _EMPTY.copy()
    return duckdb.sql(
        f"SELECT * FROM {_read(glob)} ORDER BY snapshot_ts DESC"
    ).df()


def timeseries(vm_type: str = "preemptible", glob: str = DATA_GLOB) -> pd.DataFrame:
    """Full time series of `available` for a vm_type, one row per snapshot/config."""
    if not _has_data(glob):
        return _EMPTY.copy()
    return duckdb.sql(
        f"""
        SELECT snapshot_ts, region, fabric, platform, preset_name,
               available, "limit", availability_level, data_state, effective_at
        FROM {_read(glob)}
        WHERE vm_type = '{vm_type}'
        ORDER BY snapshot_ts
        """
    ).df()


def fresh_timeseries(
    vm_type: str = "preemptible", glob: str = DATA_GLOB, drop_stale: bool = True
) -> pd.DataFrame:
    """Timeseries collapsed to *genuine* readings (one row per new `effective_at`).

    The Nebius capacity API refreshes each metric only every ~15-25 min, but we
    poll every 5 min, so the raw series repeats each reading ~4-5x. This keeps
    only the first snapshot at which a new `effective_at` appeared per config,
    optionally dropping rows the API itself marked STALE. Use for anything that
    assumes independent observations (anomaly scoring, cadence stats); use plain
    `timeseries` for time-weighted metrics where every 5-min slot counts equally.
    """
    if not _has_data(glob):
        return _EMPTY.copy()
    stale_pred = "AND data_state IS DISTINCT FROM 'STALE'" if drop_stale else ""
    return duckdb.sql(
        f"""
        WITH t AS (
            SELECT snapshot_ts, region, fabric, platform, preset_name,
                   available, "limit", availability_level, data_state, effective_at,
                   lag(effective_at) OVER (
                       PARTITION BY region, fabric, platform, preset_name
                       ORDER BY snapshot_ts
                   ) AS _prev_eff
            FROM {_read(glob)}
            WHERE vm_type = '{vm_type}'
        )
        SELECT * EXCLUDE (_prev_eff) FROM t
        WHERE (_prev_eff IS NULL OR effective_at IS DISTINCT FROM _prev_eff)
              {stale_pred}
        ORDER BY snapshot_ts
        """
    ).df()


def availability_stats(
    vm_type: str = "preemptible", glob: str = DATA_GLOB
) -> pd.DataFrame:
    """Per-config min / max / current available VMs over the collected history."""
    if not _has_data(glob):
        return _EMPTY.copy()
    return duckdb.sql(
        f"""
        WITH d AS (
            SELECT region, fabric, platform, preset_name, snapshot_ts,
                   COALESCE(available, 0) AS available
            FROM {_read(glob)}
            WHERE vm_type = '{vm_type}'
        )
        SELECT platform, region, fabric, preset_name,
               arg_max(available, snapshot_ts) AS current_available,
               min(available) AS min_available,
               max(available) AS max_available,
               median(available) AS median_available,
               round(100.0 * count(*) FILTER (WHERE available > 0) / count(*), 1)
                   AS uptime_pct
        FROM d
        GROUP BY platform, region, fabric, preset_name
        ORDER BY platform, region, fabric, preset_name
        """
    ).df()


def history_span_days(glob: str = DATA_GLOB) -> float:
    """Number of days spanned by the collected data (0 if none)."""
    if not _has_data(glob):
        return 0.0
    row = duckdb.sql(
        f"""
        SELECT date_diff('hour', min(snapshot_ts), max(snapshot_ts)) / 24.0 AS days
        FROM {_read(glob)}
        """
    ).fetchone()
    return round(float(row[0]), 1) if row and row[0] is not None else 0.0


def _config_filtered(
    vm_type: str,
    glob: str,
    platform: str | None,
    region: str | None,
    fabric: str | None,
    preset_name: str | None,
) -> pd.DataFrame:
    """Timeseries rows for one config, `available` null-filled to 0."""
    df = timeseries(vm_type, glob)
    if df.empty:
        return df
    if platform:
        df = df[df["platform"] == platform]
    if region:
        df = df[df["region"] == region]
    if preset_name:
        df = df[df["preset_name"] == preset_name]
    if fabric is None or (isinstance(fabric, float) and pd.isna(fabric)):
        df = df[df["fabric"].isna()]
    else:
        df = df[df["fabric"] == fabric]
    df = df.copy()
    df["available"] = df["available"].fillna(0)
    return df


def _local_hours(df: pd.DataFrame, tz: str) -> pd.Series:
    return pd.to_datetime(df["snapshot_ts"], utc=True).dt.tz_convert(tz)


def hourly_profile(
    vm_type: str,
    glob: str,
    tz: str,
    platform: str | None = None,
    region: str | None = None,
    fabric: str | None = None,
    preset_name: str | None = None,
) -> pd.DataFrame:
    """Availability by hour-of-day (in tz) for one config: avg/median/max/uptime."""
    df = _config_filtered(vm_type, glob, platform, region, fabric, preset_name)
    if df.empty:
        return df
    local = _local_hours(df, tz)
    df = df.assign(hour=local.dt.hour)
    g = df.groupby("hour").agg(
        avg_available=("available", "mean"),
        median_available=("available", "median"),
        max_available=("available", "max"),
        uptime_pct=("available", lambda s: round(100.0 * (s > 0).mean(), 1)),
        samples=("available", "size"),
    )
    g = g.reindex(range(24))
    g["avg_available"] = g["avg_available"].round(1)
    return g.reset_index().rename(columns={"index": "hour"})


def weekday_hour_profile(
    vm_type: str,
    glob: str,
    tz: str,
    metric: str = "avg_available",
    platform: str | None = None,
    region: str | None = None,
    fabric: str | None = None,
    preset_name: str | None = None,
) -> pd.DataFrame:
    """Long-format weekday × hour grid of `metric` for one config (for a heatmap)."""
    df = _config_filtered(vm_type, glob, platform, region, fabric, preset_name)
    if df.empty:
        return df
    local = _local_hours(df, tz)
    df = df.assign(hour=local.dt.hour, weekday=local.dt.day_name())
    grp = df.groupby(["weekday", "hour"])["available"]
    if metric == "uptime_pct":
        series = grp.apply(lambda s: round(100.0 * (s > 0).mean(), 1))
    else:
        series = grp.mean().round(1)
    return series.reset_index(name=metric)


def availability_windows(
    vm_type: str = "preemptible", glob: str = DATA_GLOB
) -> pd.DataFrame:
    """Contiguous windows where `available > 0` per config (gaps-and-islands).

    Answers "how long does capacity stay available" for the given vm_type.
    """
    if not _has_data(glob):
        return _EMPTY.copy()
    return duckdb.sql(
        f"""
        WITH d AS (
            SELECT region, fabric, platform, preset_name, snapshot_ts,
                   (COALESCE(available, 0) > 0) AS up
            FROM {_read(glob)}
            WHERE vm_type = '{vm_type}'
        ),
        marked AS (
            SELECT *,
                   row_number() OVER (
                       PARTITION BY region, fabric, platform, preset_name
                       ORDER BY snapshot_ts
                   )
                   - row_number() OVER (
                       PARTITION BY region, fabric, platform, preset_name, up
                       ORDER BY snapshot_ts
                   ) AS grp
            FROM d
        )
        SELECT region, fabric, platform, preset_name,
               min(snapshot_ts) AS window_start,
               max(snapshot_ts) AS window_end,
               count(*) AS samples,
               date_diff('minute', min(snapshot_ts), max(snapshot_ts)) AS duration_min
        FROM marked
        WHERE up
        GROUP BY region, fabric, platform, preset_name, grp
        ORDER BY window_start DESC
        """
    ).df()


def longevity_summary(
    vm_type: str = "preemptible", glob: str = DATA_GLOB
) -> pd.DataFrame:
    """Per-config summary of availability window durations."""
    windows = availability_windows(vm_type, glob)
    if windows.empty:
        return windows
    return (
        windows.groupby(["platform", "region", "fabric", "preset_name"], as_index=False)
        .agg(
            windows=("duration_min", "count"),
            avg_min=("duration_min", "mean"),
            median_min=("duration_min", "median"),
            max_min=("duration_min", "max"),
        )
        .sort_values("avg_min", ascending=False)
    )


_COMMANDS = {
    "latest": latest_snapshot,
    "stats": availability_stats,
    "windows": availability_windows,
    "longevity": longevity_summary,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the capacity dataset")
    parser.add_argument("command", choices=_COMMANDS, help="query to run")
    parser.add_argument(
        "--vm-type",
        default="preemptible",
        help="vm_type for windows/longevity (default: preemptible)",
    )
    parser.add_argument("--glob", default=DATA_GLOB, help="parquet glob path")
    args = parser.parse_args()

    fn = _COMMANDS[args.command]
    df = fn(glob=args.glob) if args.command == "latest" else fn(
        vm_type=args.vm_type, glob=args.glob
    )
    if df.empty:
        print("(no data)")
        return
    with pd.option_context("display.max_rows", 200, "display.width", 200):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()

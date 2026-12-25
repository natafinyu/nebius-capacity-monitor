"""Per-market capacity intelligence.

Each preemptible "market" is one (platform · region · fabric · preset) supply
pool with its own dynamics. This module profiles every market on the dimensions
that drive an elastic-cluster buffer decision, and turns them into an n+k policy
recommendation.

Two families of metric, deliberately computed from different views of the data:

  * time-weighted (uptime, availability levels) — every 5-min poll is an equal
    slice of wall-clock, so the raw series is correct here.
  * observation-based (reading cadence, staleness, dup factor) — these need the
    *genuine* readings, because the API refreshes only every ~15-25 min while we
    poll every 5 min (see analysis.query.fresh_timeseries).

Volatility (drops-to-zero, up/down windows) is transition-based and so is robust
to the oversampling either way.

CLI:
    python -m analysis.market                       # table of all markets
    python -m analysis.market --platform gpu-h100-sxm --region eu-north1 \
        --fabric fabric-4 --preset 8gpu-128vcpu-1600gb   # one market, detailed
"""
from __future__ import annotations

import argparse
import math

import duckdb
import pandas as pd

from analysis.query import DATA_GLOB, _has_data, _read

# platform-wide preemptible blackout above this share ⇒ correlated crunch risk
_WIDE_BLACKOUT_PCT = 1.0


def _market_sql(glob: str) -> str:
    r = _read(glob)
    return f"""
    WITH base AS (
        SELECT snapshot_ts, region, fabric, platform, preset_name,
               gpu_count,
               COALESCE(available, 0) AS av,
               COALESCE("limit", 0)   AS lim,
               data_state, effective_at
        FROM {r}
        WHERE vm_type = 'preemptible'
    ),
    lagged AS (
        SELECT *,
            lag(av) OVER w AS prev_av,
            row_number() OVER w AS rn
        FROM base
        WINDOW w AS (PARTITION BY region, fabric, platform, preset_name
                     ORDER BY snapshot_ts)
    ),
    islands AS (
        SELECT *,
            rn - row_number() OVER (
                PARTITION BY region, fabric, platform, preset_name, (av > 0)
                ORDER BY snapshot_ts
            ) AS grp
        FROM lagged
    ),
    windows AS (
        SELECT region, fabric, platform, preset_name,
               (av > 0) AS up, grp, count(*) * 5 AS dur_min
        FROM islands
        GROUP BY region, fabric, platform, preset_name, (av > 0), grp
    ),
    upwin AS (
        SELECT region, fabric, platform, preset_name,
               count(*) AS up_windows,
               round(median(dur_min), 0) AS up_median_min,
               round(avg(dur_min), 0)    AS up_avg_min,
               max(dur_min)              AS up_max_min
        FROM windows WHERE up GROUP BY 1, 2, 3, 4
    ),
    downwin AS (
        SELECT region, fabric, platform, preset_name,
               count(*) AS blackouts,
               round(median(dur_min), 0)              AS blackout_median_min,
               round(quantile_cont(dur_min, 0.95), 0) AS blackout_p95_min,
               max(dur_min)                           AS blackout_max_min
        FROM windows WHERE NOT up GROUP BY 1, 2, 3, 4
    ),
    agg AS (
        SELECT region, fabric, platform, preset_name,
               any_value(gpu_count)               AS gpu_count,
               max(lim)                            AS cap,
               arg_max(av, snapshot_ts)            AS current_available,
               min(av) AS min_available, round(median(av), 0) AS median_available,
               max(av) AS max_available,
               round(100.0 * count(*) FILTER (WHERE av > 0) / count(*), 1)
                   AS uptime_pct,
               round(100.0 * count(*) FILTER (WHERE lim > 0 AND av >= lim)
                     / count(*), 1)               AS pct_at_cap,
               count(*)                            AS polls,
               count(DISTINCT effective_at)        AS readings,
               round(count(*) * 1.0
                     / NULLIF(count(DISTINCT effective_at), 0), 2) AS dup_factor,
               round(100.0 * count(*) FILTER (WHERE data_state = 'STALE')
                     / count(*), 1)               AS pct_stale,
               sum(CASE WHEN prev_av > 0 AND av = 0 THEN 1 ELSE 0 END) AS drops_to_zero,
               date_diff('minute', min(snapshot_ts), max(snapshot_ts)) / 60.0
                   AS span_hr
        FROM lagged
        GROUP BY region, fabric, platform, preset_name
    )
    SELECT a.platform, a.region, a.fabric, a.preset_name, a.gpu_count,
           a.cap, a.current_available, a.min_available, a.median_available,
           a.max_available, a.pct_at_cap, a.uptime_pct,
           a.drops_to_zero,
           round(a.span_hr / NULLIF(a.drops_to_zero, 0), 1) AS mtbf_hr,
           u.up_windows, u.up_median_min, u.up_avg_min, u.up_max_min,
           d.blackouts, d.blackout_median_min, d.blackout_p95_min, d.blackout_max_min,
           a.polls, a.readings, a.dup_factor, a.pct_stale,
           round(a.span_hr * 60.0 / NULLIF(a.readings, 0), 1) AS refresh_min
    FROM agg a
    LEFT JOIN upwin   u USING (region, fabric, platform, preset_name)
    LEFT JOIN downwin d USING (region, fabric, platform, preset_name)
    """


def _platform_sql(glob: str) -> str:
    """Platform-level diversification & correlated-crunch view."""
    r = _read(glob)
    return f"""
    WITH snap AS (
        SELECT platform, snapshot_ts,
            max(CASE WHEN vm_type = 'preemptible' AND COALESCE(available, 0) > 0
                     THEN 1 ELSE 0 END) AS pe_up,
            max(CASE WHEN vm_type = 'on_demand' AND COALESCE(available, 0) > 0
                     THEN 1 ELSE 0 END) AS od_up
        FROM {r}
        GROUP BY platform, snapshot_ts
    ),
    mkts AS (
        SELECT platform, count(DISTINCT (region, fabric, preset_name)) AS markets
        FROM {r} WHERE vm_type = 'preemptible' GROUP BY platform
    )
    SELECT s.platform,
           m.markets,
           round(100.0 * avg(s.pe_up), 1)                         AS union_uptime_pct,
           round(100.0 * avg(CASE WHEN s.pe_up = 0 THEN 1 ELSE 0 END), 2)
               AS wide_blackout_pct,
           round(100.0 * avg(CASE WHEN s.pe_up = 0 AND s.od_up = 0 THEN 1 ELSE 0 END), 2)
               AS no_capacity_pct
    FROM snap s JOIN mkts m USING (platform)
    GROUP BY s.platform, m.markets
    """


def _classify(row: pd.Series, warmup_min: float) -> pd.Series:
    """Attach an n+k policy recommendation to a market profile row.

    k (warm buffer) is churn-driven via Little's law and rounds to ~1; the real
    decision is the on-demand floor, set by whether the market can lose its whole
    pool with nowhere to fail over to.
    """
    drops_per_hr = (row["drops_to_zero"] / (row["polls"] * 5 / 60.0)
                    if row["polls"] else 0.0)
    warming = drops_per_hr * (warmup_min / 60.0)          # concurrent refills
    k = 0 if row["drops_to_zero"] == 0 else max(1, math.ceil(warming + 0.5))

    diversified = row.get("markets", 1) > 1 and row.get("union_uptime_pct", 0) >= 99.9
    wide = row.get("wide_blackout_pct", 0) > _WIDE_BLACKOUT_PCT
    no_cap = row.get("no_capacity_pct", 0) > 0

    if wide and no_cap:
        policy, floor = "best-effort only", "N (or don't use for SLO)"
    elif diversified:
        policy, floor = "preemptible-first", "0"
    elif wide:
        policy, floor = "needs on-demand floor", "sized to worst blackout"
    else:
        policy, floor = "single-pool: safety floor", "1"

    return pd.Series(
        {"rec_k": k, "od_floor": floor, "policy": policy,
         "warm_replicas": round(warming, 3)}
    )


def market_profiles(glob: str = DATA_GLOB, warmup_min: float = 6.0) -> pd.DataFrame:
    """One row per preemptible market with supply, volatility, freshness and a
    recommended n+k policy. `warmup_min` = replacement warm-up time for the
    model you intend to serve (drives the buffer size)."""
    if not _has_data(glob):
        return pd.DataFrame()
    m = duckdb.sql(_market_sql(glob)).df()
    p = duckdb.sql(_platform_sql(glob)).df()
    df = m.merge(p, on="platform", how="left")
    rec = df.apply(lambda r: _classify(r, warmup_min), axis=1)
    df = pd.concat([df, rec], axis=1)
    return df.sort_values(["uptime_pct", "mtbf_hr"], ascending=[False, False],
                          na_position="last").reset_index(drop=True)


def _fabric_match(series: pd.Series, fabric) -> pd.Series:
    if fabric is None:
        return series.isna()
    return series == fabric


def describe_market(
    platform: str,
    region: str,
    fabric,
    preset_name: str,
    glob: str = DATA_GLOB,
    warmup_min: float = 6.0,
) -> str:
    """Human-readable profile of one market."""
    df = market_profiles(glob, warmup_min)
    if df.empty:
        return "(no data)"
    sel = df[
        (df["platform"] == platform)
        & (df["region"] == region)
        & (df["preset_name"] == preset_name)
        & _fabric_match(df["fabric"], fabric)
    ]
    if sel.empty:
        return f"(no market matched {platform} | {region} | {fabric} | {preset_name})"
    r = sel.iloc[0]
    fab = fabric if fabric is not None else "—"
    L = [
        f"MARKET  {platform} | {region} | {fab} | {preset_name}",
        f"  gpus/vm {int(r['gpu_count'])}   quota cap {int(r['cap'])}   "
        f"current {int(r['current_available'])}",
        "",
        "SUPPLY",
        f"  available   min {int(r['min_available'])}  median {int(r['median_available'])}"
        f"  max {int(r['max_available'])}   (pegged at quota {r['pct_at_cap']}% of the time)",
        f"  uptime      {r['uptime_pct']}% of wall-clock has launchable capacity",
        "",
        "VOLATILITY",
        f"  drops→0     {int(r['drops_to_zero'])} events   MTBF {r['mtbf_hr']} h",
        f"  up-window   median {_m(r['up_median_min'])}  avg {_m(r['up_avg_min'])}"
        f"  max {_m(r['up_max_min'])}",
        f"  blackout    {_int(r['blackouts'])} events  median {_m(r['blackout_median_min'])}"
        f"  p95 {_m(r['blackout_p95_min'])}  max {_m(r['blackout_max_min'])}",
        "",
        "DATA QUALITY",
        f"  polls {int(r['polls'])}  genuine readings {int(r['readings'])}"
        f"  (dup {r['dup_factor']}x)  stale {r['pct_stale']}%"
        f"  source refresh ~{r['refresh_min']} min",
        "",
        "DIVERSIFICATION (platform-level)",
        f"  markets in platform {_int(r.get('markets'))}   "
        f"union uptime {r.get('union_uptime_pct')}%   "
        f"platform-wide blackout {r.get('wide_blackout_pct')}%   "
        f"zero-capacity (pe & od both out) {r.get('no_capacity_pct')}%",
        "",
        f"RECOMMENDATION (warm-up {warmup_min:g} min)",
        f"  policy      {r['policy']}",
        f"  warm buffer k = {int(r['rec_k'])}   on-demand floor f = {r['od_floor']}",
    ]
    return "\n".join(L)


def _m(v) -> str:
    if pd.isna(v):
        return "—"
    v = float(v)
    return f"{v/60:.1f}h" if v >= 120 else f"{int(v)}m"


def _int(v) -> str:
    return "—" if pd.isna(v) else str(int(v))


_TABLE_COLS = [
    "platform", "region", "fabric", "preset_name", "gpu_count", "cap",
    "current_available", "pct_at_cap", "uptime_pct", "drops_to_zero", "mtbf_hr",
    "blackout_p95_min", "dup_factor", "pct_stale", "rec_k", "od_floor", "policy",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-market capacity intelligence")
    parser.add_argument("--glob", default=DATA_GLOB, help="parquet glob path")
    parser.add_argument("--warmup-min", type=float, default=6.0,
                        help="replacement warm-up minutes (buffer sizing)")
    parser.add_argument("--platform")
    parser.add_argument("--region")
    parser.add_argument("--fabric", help="omit / 'none' for null fabric")
    parser.add_argument("--preset")
    args = parser.parse_args()

    single = args.platform and args.region and args.preset
    if single:
        fab = None if args.fabric in (None, "none", "None", "") else args.fabric
        print(describe_market(args.platform, args.region, fab, args.preset,
                              glob=args.glob, warmup_min=args.warmup_min))
        return

    df = market_profiles(args.glob, args.warmup_min)
    if df.empty:
        print("(no data)")
        return
    with pd.option_context("display.max_rows", 200, "display.width", 240,
                           "display.max_columns", 30):
        print(df[_TABLE_COLS].to_string(index=False))


if __name__ == "__main__":
    main()

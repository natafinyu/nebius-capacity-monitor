"""Streamlit dashboard for Nebius GPU capacity history.

Run from the project root:
    streamlit run dashboard/app.py
"""
import os
import sys

# Make the sibling `analysis` package importable regardless of launch dir.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from analysis.insights import spot_insights  # noqa: E402
from analysis.market import market_profiles  # noqa: E402
from analysis.query import (  # noqa: E402
    availability_stats,
    availability_windows,
    history_span_days,
    hourly_profile,
    latest_snapshot,
    longevity_summary,
    read_anomalies,
    timeseries,
    weekday_hour_profile,
)

DATA_GLOB = os.environ.get("DATA_GLOB", "data/gpu_capacity/**/*.parquet")
ANOMALY_GLOB = os.environ.get("ANOMALY_GLOB", "data/anomalies/**/*.parquet")

_LEVEL_ORDER = ["HIGH", "MEDIUM", "LOW", "LIMIT_REACHED", "UNKNOWN"]
_LEVEL_COLOR = {
    "HIGH": "#22c55e",
    "MEDIUM": "#eab308",
    "LOW": "#ef4444",
    "LIMIT_REACHED": "#6b7280",
    "UNKNOWN": "#9ca3af",
}

st.set_page_config(page_title="Nebius GPU Capacity", layout="wide")

# Hover tooltips for table columns (shown on the column header). Columns not
# present in a given table are ignored by Streamlit, so one config fits all.
COLUMN_CONFIG = {
    "snapshot_ts": st.column_config.Column(help="When this snapshot was polled (UTC)"),
    "date": st.column_config.Column(help="Partition date (YYYY-MM-DD)"),
    "region": st.column_config.Column(help="Nebius region (e.g. eu-north1)"),
    "fabric": st.column_config.Column(
        help="InfiniBand fabric / cluster within the region"
    ),
    "platform": st.column_config.Column(help="GPU platform (e.g. gpu-h100-sxm)"),
    "preset_name": st.column_config.Column(help="VM preset: GPUs, vCPUs and RAM"),
    "vcpu_count": st.column_config.Column(help="vCPUs in the preset"),
    "memory_gib": st.column_config.Column(help="RAM in the preset (GiB)"),
    "gpu_count": st.column_config.Column(help="Number of GPUs in the preset"),
    "gpu_memory_gb": st.column_config.Column(help="GPU memory per GPU (GB)"),
    "vm_type": st.column_config.Column(
        help="Allocation type: on_demand, preemptible, or reserved"
    ),
    "available": st.column_config.Column(
        help="VMs you can launch right now (clipped by your quota). 0 = none available"
    ),
    "limit": st.column_config.Column(help="Your quota limit for this configuration"),
    "availability_level": st.column_config.Column(
        help="Chance of launch: HIGH / MEDIUM / LOW / LIMIT_REACHED / UNKNOWN"
    ),
    "data_state": st.column_config.Column(
        help="Data freshness reported by Nebius: FRESH / STALE / UNKNOWN"
    ),
    "effective_at": st.column_config.Column(
        help="When Nebius last measured this capacity (UTC)"
    ),
    # min/max/current stats table
    "current_available": st.column_config.Column(
        help="Available preemptible VMs in the latest snapshot"
    ),
    "min_available": st.column_config.Column(
        help="Lowest available count seen across all collected snapshots"
    ),
    "max_available": st.column_config.Column(
        help="Highest available count seen across all collected snapshots"
    ),
    "median_available": st.column_config.NumberColumn(
        help="Median available count across all collected snapshots",
        format="%.0f",
    ),
    "uptime_pct": st.column_config.NumberColumn(
        help="Share of snapshots where this config had at least 1 VM available",
        format="%.1f%%",
    ),
    # anomalies
    "consensus": st.column_config.NumberColumn(
        help="Consensus anomaly score (0–1): mean of the detectors' normalized scores",
        format="%.2f",
    ),
    "votes": st.column_config.Column(
        help="How many detectors flagged this point (≥2 = higher confidence)"
    ),
    "detectors": st.column_config.Column(help="Which detectors fired"),
    # longevity summary
    "windows": st.column_config.Column(
        help="Number of availability windows (periods with available > 0) observed"
    ),
    "avg_min": st.column_config.Column(help="Average window duration (minutes)"),
    "median_min": st.column_config.Column(help="Median window duration (minutes)"),
    "max_min": st.column_config.Column(help="Longest window duration (minutes)"),
    # individual windows
    "window_start": st.column_config.Column(
        help="Start of the availability window (UTC)"
    ),
    "window_end": st.column_config.Column(help="End of the availability window (UTC)"),
    "samples": st.column_config.Column(help="Number of snapshots within the window"),
    "duration_min": st.column_config.Column(
        help="Window duration in minutes (end − start)"
    ),
    # per-market intelligence
    "cap": st.column_config.Column(help="Quota cap (limit); available is clipped to this"),
    "pct_at_cap": st.column_config.NumberColumn(
        help="Share of time available is pegged at the quota cap (right-censored — "
        "true surplus may be higher)",
        format="%.1f%%",
    ),
    "drops_to_zero": st.column_config.Column(
        help="Times preemptible capacity fell to zero (capacity-loss events)"
    ),
    "mtbf_hr": st.column_config.NumberColumn(
        help="Mean hours between drops-to-zero (blank = never dropped)", format="%.1f"
    ),
    "blackout_p95_min": st.column_config.NumberColumn(
        help="95th-percentile blackout (available=0) duration, minutes", format="%.0f"
    ),
    "dup_factor": st.column_config.NumberColumn(
        help="Polls per genuine reading. API refreshes ~15-25 min but we poll every "
        "5 min, so readings repeat ~4-5x",
        format="%.2fx",
    ),
    "pct_stale": st.column_config.NumberColumn(
        help="Share of rows the API tagged data_state=STALE", format="%.1f%%"
    ),
    "rec_k": st.column_config.Column(
        help="Recommended warm buffer size (spare ready replicas) for the chosen warm-up"
    ),
    "od_floor": st.column_config.Column(
        help="Recommended on-demand floor: always-on nodes immune to preemption"
    ),
    "policy": st.column_config.Column(
        help="Sourcing recommendation: preemptible-first (f=0), safety floor, or "
        "best-effort only (correlated blackout risk)"
    ),
    "n": st.column_config.Column(help="Number of rows aggregated into this group"),
    # insights
    "insight": st.column_config.Column(
        help="Plain-language description of the detected pattern", width="large"
    ),
    "scope": st.column_config.Column(
        help="Aggregation level: overall / region / platform / region×platform"
    ),
    "segment": st.column_config.Column(help="The specific region/platform analysed"),
    "dimension": st.column_config.Column(
        help="Pattern type: weekend / dayofweek / timeofday / trend"
    ),
    "detail": st.column_config.Column(help="Which bucket (e.g. weekend, 06:00–12:00)"),
    "effect": st.column_config.NumberColumn(
        help="Relative difference vs baseline (0.22 = +22%)", format="%.2f"
    ),
    "p_adj": st.column_config.NumberColumn(
        help="Benjamini-Hochberg FDR-adjusted p-value (lower = more significant)",
        format="%.3f",
    ),
    "confidence": st.column_config.Column(
        help="high (adj p<0.01) / medium (<0.05) / low (<0.15 or few samples)"
    ),
}

# Dimensions the user can group any table by.
_DIM_COLS = [
    "platform", "region", "fabric", "preset_name", "vm_type",
    "availability_level", "data_state", "anomaly_type", "policy",
    "scope", "dimension", "confidence",
]
# Columns averaged when grouping (rates / percentages / durations / ratios).
# Every other numeric column is summed (counts, quotas, available VMs, buffers).
_MEAN_COLS = {
    "uptime_pct", "pct_stale", "pct_at_cap", "dup_factor", "mtbf_hr", "refresh_min",
    "union_uptime_pct", "wide_blackout_pct", "no_capacity_pct", "consensus",
    "median_available", "avg_min", "median_min", "max_min", "duration_min",
    "up_median_min", "up_avg_min", "up_max_min",
    "blackout_median_min", "blackout_p95_min", "blackout_max_min",
    "effect", "p_adj",
}


def _group(df: pd.DataFrame, by: list) -> pd.DataFrame:
    """Aggregate df by dimension columns: counts summed, rate/duration columns
    averaged, plus an `n` group-size. Non-numeric columns are dropped."""
    num = [c for c in df.select_dtypes("number").columns if c not in by]
    aggs = {c: ("mean" if c in _MEAN_COLS else "sum") for c in num}
    grouped = df.groupby(by, dropna=False)
    g = grouped.agg(aggs)
    for c in g.columns:
        if c in _MEAN_COLS:
            g[c] = g[c].round(1)
    g.insert(0, "n", grouped.size())
    return g.reset_index()


def render_table(df: pd.DataFrame, key: str, cols: list | None = None) -> None:
    """A dataframe with an optional 'Group by' aggregation control above it."""
    if cols is not None:
        df = df[cols]
    dims = [c for c in _DIM_COLS if c in df.columns]
    by = (
        st.multiselect(
            "Group by", dims, key=f"grp_{key}",
            help="Aggregate rows by one or more dimensions. Counts are summed; "
            "percentages, rates and durations are averaged; `n` = rows per group.",
        )
        if dims
        else []
    )
    show = _group(df, by) if by else df
    st.dataframe(
        show, use_container_width=True, hide_index=True, column_config=COLUMN_CONFIG
    )


@st.cache_data(ttl=60)
def _latest():
    return latest_snapshot(DATA_GLOB)


@st.cache_data(ttl=60)
def _timeseries(vm_type):
    return timeseries(vm_type, DATA_GLOB)


@st.cache_data(ttl=60)
def _stats(vm_type):
    return availability_stats(vm_type, DATA_GLOB)


@st.cache_data(ttl=60)
def _hourly(vm_type, tz, platform, region, fabric, preset_name):
    return hourly_profile(
        vm_type, DATA_GLOB, tz, platform, region, fabric, preset_name
    )


@st.cache_data(ttl=60)
def _weekday_hour(vm_type, tz, metric, platform, region, fabric, preset_name):
    return weekday_hour_profile(
        vm_type, DATA_GLOB, tz, metric, platform, region, fabric, preset_name
    )


@st.cache_data(ttl=60)
def _span_days():
    return history_span_days(DATA_GLOB)


@st.cache_data(ttl=60)
def _anomalies():
    return read_anomalies(ANOMALY_GLOB)


@st.cache_data(ttl=60)
def _markets(warmup_min):
    return market_profiles(DATA_GLOB, warmup_min)


@st.cache_data(ttl=60)
def _insights(tz, min_effect, include_low):
    return spot_insights(DATA_GLOB, tz, min_effect, include_low=include_low)


MARKET_COLS = [
    "platform", "region", "fabric", "preset_name", "gpu_count", "cap",
    "current_available", "pct_at_cap", "uptime_pct", "drops_to_zero", "mtbf_hr",
    "blackout_p95_min", "dup_factor", "pct_stale", "rec_k", "od_floor", "policy",
]


TIMEZONES = [
    "UTC",
    "Asia/Jerusalem",
    "Europe/London",
    "Europe/Amsterdam",
    "US/Eastern",
    "US/Central",
    "US/Pacific",
]
_METRIC_LABELS = {
    "avg_available": "Average available VMs",
    "uptime_pct": "% of time available",
}


@st.cache_data(ttl=60)
def _longevity(vm_type):
    return longevity_summary(vm_type, DATA_GLOB)


@st.cache_data(ttl=60)
def _windows(vm_type):
    return availability_windows(vm_type, DATA_GLOB)


def _config_label(row) -> str:
    return f"{row['platform']} | {row['region']} | {row['fabric']} | {row['preset_name']}"


st.title("Nebius GPU Capacity Monitor")

latest = _latest()
if latest.empty:
    st.warning(
        "No data yet. Run the collector first: `python -m collector.poller --once`"
    )
    st.stop()

st.caption(f"Latest snapshot: {latest['snapshot_ts'].max()}  •  source: `{DATA_GLOB}`")

# ---- Sidebar filters ----
st.sidebar.header("Filters")
platforms = sorted(latest["platform"].dropna().unique())
regions = sorted(latest["region"].dropna().unique())
vm_types = ["preemptible", "on_demand", "reserved"]

sel_platforms = st.sidebar.multiselect("Platform", platforms, default=platforms)
sel_regions = st.sidebar.multiselect("Region", regions, default=regions)
sel_vm_type = st.sidebar.selectbox("VM type (charts)", vm_types, index=0)

# ---- Tab 1: live table ----
(
    tab_live, tab_trend, tab_best, tab_insights, tab_markets, tab_anom,
    tab_longevity,
) = st.tabs(
    [
        "Live snapshot",
        "Availability over time",
        "Best launch times",
        "Insights & trends",
        "Markets",
        "Anomalies",
        "Preemptible longevity",
    ]
)

with tab_live:
    view = latest[
        latest["platform"].isin(sel_platforms) & latest["region"].isin(sel_regions)
    ].copy()

    c1, c2, c3 = st.columns(3)
    pre = view[view["vm_type"] == "preemptible"]
    c1.metric("Preemptible VMs available (sum)", int(pre["available"].fillna(0).sum()))
    c2.metric("Configs with preemptible > 0", int((pre["available"].fillna(0) > 0).sum()))
    c3.metric("Configs tracked", pre.shape[0])

    render_table(
        view,
        "live",
        cols=[
            "platform",
            "region",
            "fabric",
            "preset_name",
            "vm_type",
            "available",
            "limit",
            "availability_level",
            "data_state",
            "effective_at",
        ],
    )

with tab_trend:
    try:
        st.subheader(f"{sel_vm_type} — available VMs (min / max / current)")
        stats = _stats(sel_vm_type)
        if stats.empty:
            st.info("No data yet.")
        else:
            stats = stats[
                stats["platform"].isin(sel_platforms)
                & stats["region"].isin(sel_regions)
            ]
            render_table(stats, "trend_stats")

        st.subheader(f"{sel_vm_type} — trend")
        ts = _timeseries(sel_vm_type)
        ts = ts[ts["platform"].isin(sel_platforms) & ts["region"].isin(sel_regions)]
        if ts.empty:
            st.info("No time-series data for the current filters yet.")
        else:
            ts = ts.copy()
            ts["config"] = ts.apply(_config_label, axis=1)
            configs = sorted(ts["config"].unique())
            chosen = st.multiselect(
                "Configs to plot", configs, default=configs[: min(6, len(configs))]
            )
            plot_df = ts[ts["config"].isin(chosen)]
            if not plot_df.empty:
                fig = px.line(
                    plot_df,
                    x="snapshot_ts",
                    y="available",
                    color="config",
                    markers=True,
                    title=f"{sel_vm_type} — available VMs over time",
                )
                fig.update_layout(height=500, legend_title_text="")
                st.plotly_chart(fig, use_container_width=True)
    except Exception as e:  # noqa: BLE001 - isolate tab failures
        st.error(f"Could not load time series: {e}")

with tab_best:
    try:
        st.subheader("When is capacity usually available? (insight engine)")
        span = _span_days()
        stats_all = _stats(sel_vm_type)
        cfgs = (
            stats_all[
                stats_all["platform"].isin(sel_platforms)
                & stats_all["region"].isin(sel_regions)
            ].copy()
            if not stats_all.empty
            else stats_all
        )
        if cfgs.empty:
            st.info("No data / no configs match the current filters yet.")
        else:
            cfgs["label"] = cfgs.apply(
                lambda r: f"{r['platform']} | {r['region']} | "
                f"{r['fabric'] if pd.notna(r['fabric']) else '—'} | {r['preset_name']}",
                axis=1,
            )
            c1, c2, c3 = st.columns([3, 1, 1])
            chosen = c1.selectbox("Config", cfgs["label"].tolist())
            tz = c2.selectbox("Timezone", TIMEZONES, index=0)
            metric = c3.selectbox(
                "Rank by", list(_METRIC_LABELS), format_func=lambda m: _METRIC_LABELS[m]
            )
            row = cfgs[cfgs["label"] == chosen].iloc[0]
            fabric_val = row["fabric"] if pd.notna(row["fabric"]) else None

            if span < 2:
                st.warning(
                    f"Only ~{span} days of history so far — hour-of-day patterns "
                    "become reliable after ~1–2 weeks. Treat these as early signals."
                )

            prof = _hourly(
                sel_vm_type, tz, row["platform"], row["region"], fabric_val,
                row["preset_name"],
            )
            if prof.empty or prof["samples"].fillna(0).sum() == 0:
                st.info("No samples for this config yet.")
            else:
                fig = px.bar(
                    prof,
                    x="hour",
                    y=metric,
                    title=f"{_METRIC_LABELS[metric]} by hour of day ({tz})",
                )
                fig.update_layout(
                    height=380,
                    xaxis=dict(dtick=1, title="hour of day"),
                    yaxis_title=_METRIC_LABELS[metric],
                )
                st.plotly_chart(fig, use_container_width=True)

                valid = prof.dropna(subset=[metric])
                if not valid.empty:
                    unit = "%" if metric == "uptime_pct" else " VMs"

                    def _fmt(dfh):
                        return ", ".join(
                            f"{int(h):02d}:00 ({v:g}{unit})"
                            for h, v in zip(dfh["hour"], dfh[metric])
                        )

                    top = valid.sort_values(metric, ascending=False).head(3)
                    low = valid.sort_values(metric, ascending=True).head(3)
                    st.markdown(f"**🟢 Best hours** ({tz}): {_fmt(top)}")
                    st.markdown(f"**🔴 Worst hours** ({tz}): {_fmt(low)}")

                st.subheader("Weekday × hour")
                wh = _weekday_hour(
                    sel_vm_type, tz, metric, row["platform"], row["region"],
                    fabric_val, row["preset_name"],
                )
                if not wh.empty:
                    order = [
                        "Monday", "Tuesday", "Wednesday", "Thursday",
                        "Friday", "Saturday", "Sunday",
                    ]
                    pivot = wh.pivot(
                        index="weekday", columns="hour", values=metric
                    ).reindex(order)
                    hm = px.imshow(
                        pivot,
                        aspect="auto",
                        color_continuous_scale="Viridis",
                        labels=dict(
                            color=_METRIC_LABELS[metric], x="hour of day", y=""
                        ),
                        title=f"{_METRIC_LABELS[metric]} by weekday × hour ({tz})",
                    )
                    hm.update_layout(height=320)
                    st.plotly_chart(hm, use_container_width=True)

                st.caption(
                    f"Based on ~{span} days of data · "
                    f"{int(prof['samples'].fillna(0).sum())} snapshots for this config."
                )
    except Exception as e:  # noqa: BLE001 - isolate tab failures
        st.error(f"Could not build insights: {e}")

with tab_insights:
    try:
        st.subheader("Consistent patterns in preemptible behaviour")
        st.caption(
            "Automatically mined trend & seasonality patterns (weekend, day-of-week, "
            "time-of-day, and directional trend), tested for significance so we don't "
            "report noise. Daily-aggregated with a Mann-Whitney U test and "
            "Benjamini-Hochberg FDR correction."
        )
        c1, c2, c3 = st.columns([2, 1, 1])
        tz = c1.selectbox("Timezone", TIMEZONES, index=0, key="ins_tz")
        min_effect = c2.slider(
            "Min effect size", 0.05, 0.50, 0.15, 0.05,
            help="Only surface patterns at least this large (relative difference).",
        )
        include_low = c3.checkbox(
            "Include low-confidence", value=False,
            help="Also show weaker patterns (adjusted p up to 0.15).",
        )
        span = _span_days()
        if span < 14:
            st.warning(
                f"Only ~{span} days of history. Weekend/time-of-day patterns firm up "
                "after a few weeks; day-of-week needs 3+ weeks. Trends are already "
                "meaningful. Treat weekly patterns as early signals."
            )
        ins = _insights(tz, min_effect, include_low)
        if ins.empty:
            st.info(
                "No patterns cleared the significance + effect-size bar yet. Try a "
                "lower min effect, enable low-confidence, or wait for more history."
            )
        else:
            ins = ins[ins["scope"].isin([
                "overall", "region", "platform", "region×platform",
            ])].copy()
            emoji = {"high": "🟢", "medium": "🟡", "low": "⚪"}
            hi = ins[ins["confidence"] != "low"]
            st.metric("Significant patterns", len(ins))
            st.markdown("#### Headlines")
            for _, r in ins.head(12).iterrows():
                st.markdown(
                    f"{emoji.get(r['confidence'], '⚪')} **{r['dimension']}** — "
                    f"{r['insight']}  \n"
                    f"<span style='color:#888;font-size:0.85em'>confidence "
                    f"{r['confidence']} · adj p={r['p_adj']:.3f} · n={r['n']} · "
                    f"scope {r['scope']}</span>",
                    unsafe_allow_html=True,
                )
            if hi.empty:
                st.caption(
                    "All patterns are low-confidence at this history length — "
                    "directionally interesting, not yet reliable."
                )
            with st.expander("All insights (table — groupable)"):
                render_table(ins, "insights")
    except Exception as e:  # noqa: BLE001 - isolate tab failures
        st.error(f"Could not build spot insights: {e}")

with tab_markets:
    try:
        st.subheader("Per-market capacity intelligence")
        st.caption(
            "Each preemptible market (platform · region · fabric · preset) profiled "
            "for supply, volatility, data quality and diversification — with an n+k "
            "buffer recommendation for building an elastic cluster on it."
        )
        warmup = st.slider(
            "Replacement warm-up (minutes) — drives buffer sizing",
            min_value=1, max_value=30, value=6,
            help="Time for a fresh node to boot, load the model, and start serving. "
            "Bigger models (e.g. Kimi ~15 min) need larger buffers.",
        )
        mkts = _markets(warmup)
        if mkts.empty:
            st.info("No data yet.")
        else:
            mkts = mkts[
                mkts["platform"].isin(sel_platforms)
                & mkts["region"].isin(sel_regions)
            ].copy()
            if mkts.empty:
                st.info("No markets match the current sidebar filters.")
            else:
                c1, c2, c3 = st.columns(3)
                c1.metric("Markets", len(mkts))
                c2.metric(
                    "Preemptible-first (f=0)",
                    int((mkts["policy"] == "preemptible-first").sum()),
                )
                c3.metric(
                    "Best-effort only",
                    int((mkts["policy"] == "best-effort only").sum()),
                )
                render_table(mkts, "markets", cols=MARKET_COLS)

                st.subheader("Market detail")
                mkts["label"] = mkts.apply(
                    lambda r: f"{r['platform']} | {r['region']} | "
                    f"{r['fabric'] if pd.notna(r['fabric']) else '—'} | "
                    f"{r['preset_name']}",
                    axis=1,
                )
                chosen = st.selectbox("Market", mkts["label"].tolist())
                r = mkts[mkts["label"] == chosen].iloc[0]

                mtbf = "—" if pd.isna(r["mtbf_hr"]) else f"{r['mtbf_hr']:g} h"
                d1, d2, d3, d4 = st.columns(4)
                d1.metric("Uptime", f"{r['uptime_pct']:g}%")
                d2.metric("MTBF (drops→0)", mtbf)
                d3.metric("Pegged at quota", f"{r['pct_at_cap']:g}%")
                d4.metric("Stale readings", f"{r['pct_stale']:g}%")

                floor = r["od_floor"]
                badge = {
                    "preemptible-first": "🟢",
                    "single-pool: safety floor": "🟡",
                    "needs on-demand floor": "🟠",
                    "best-effort only": "🔴",
                }.get(r["policy"], "⚪")
                st.markdown(
                    f"{badge} **Policy:** `{r['policy']}` — warm buffer "
                    f"**k = {int(r['rec_k'])}**, on-demand floor **f = {floor}**"
                )
                st.caption(
                    f"Supply: available min {int(r['min_available'])} / median "
                    f"{int(r['median_available'])} / max {int(r['max_available'])} "
                    f"(quota cap {int(r['cap'])}) · "
                    f"data quality: {r['dup_factor']:g}× oversampled, source refresh "
                    f"~{r['refresh_min']:g} min · "
                    f"platform diversification: {int(r['markets'])} markets, union "
                    f"uptime {r['union_uptime_pct']:g}%, platform-wide blackout "
                    f"{r['wide_blackout_pct']:g}%, zero-capacity "
                    f"{r['no_capacity_pct']:g}%"
                )
    except Exception as e:  # noqa: BLE001 - isolate tab failures
        st.error(f"Could not build market intelligence: {e}")

with tab_anom:
    try:
        st.subheader("Detected anomalies (live ML scoring)")
        anom = _anomalies()
        if anom.empty:
            st.info(
                "No anomalies recorded yet. The collector scores each new snapshot; "
                "flags appear here once a config's newest reading looks anomalous "
                "(≥2 detectors agree)."
            )
        else:
            anom = anom[
                anom["platform"].isin(sel_platforms)
                & anom["region"].isin(sel_regions)
            ]
            if anom.empty:
                st.info("No anomalies match the current sidebar filters.")
            else:
                ts = pd.to_datetime(anom["snapshot_ts"], utc=True)
                last24 = anom[ts >= ts.max() - pd.Timedelta(hours=24)]
                c1, c2, c3 = st.columns(3)
                c1.metric("Total anomalies", len(anom))
                c2.metric("Last 24h", len(last24))
                c3.metric(
                    "Configs affected",
                    anom[["platform", "region", "fabric", "preset_name"]]
                    .drop_duplicates()
                    .shape[0],
                )

                by_type = (
                    anom.groupby("anomaly_type").size().reset_index(name="count")
                    .sort_values("count", ascending=False)
                )
                fig = px.bar(
                    by_type, x="anomaly_type", y="count", title="Anomalies by type"
                )
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)

                st.subheader("Recent anomalies")
                render_table(
                    anom.head(200),
                    "anomalies",
                    cols=[
                        "snapshot_ts", "platform", "region", "fabric",
                        "preset_name", "available", "anomaly_type", "votes",
                        "consensus", "reason", "detectors",
                    ],
                )
    except Exception as e:  # noqa: BLE001 - isolate tab failures
        st.error(f"Could not load anomalies: {e}")

with tab_longevity:
    try:
        st.subheader(f"{sel_vm_type} availability windows (available > 0)")
        summary = _longevity(sel_vm_type)
        if summary.empty:
            st.info("Not enough history yet to compute availability windows.")
        else:
            summary = summary[
                summary["platform"].isin(sel_platforms)
                & summary["region"].isin(sel_regions)
            ]
            render_table(summary, "longevity_summary")
            st.subheader("Individual windows")
            windows = _windows(sel_vm_type)
            windows = windows[
                windows["platform"].isin(sel_platforms)
                & windows["region"].isin(sel_regions)
            ]
            render_table(windows, "longevity_windows")
    except Exception as e:  # noqa: BLE001 - isolate tab failures
        st.error(f"Could not load longevity data: {e}")

"""Generate the anomaly-detection report: synthetic-eval metrics, detector
recommendations, real-data flag summary, and example plots.

Run: python -m ml.report   ->   ml/report_output/anomaly_report.md (+ PNGs)
"""
from __future__ import annotations

import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ml.dataset import config_key, load_all_series, load_series  # noqa: E402
from ml.detectors.ensemble import ensemble  # noqa: E402
from ml.evaluate import TARGETS, make_synthetic, run_evaluation  # noqa: E402

OUT_DIR = Path("ml/report_output")
EXAMPLES = [
    ("gpu-b300-sxm", "uk-south1", "uk-south1-a", "8gpu-192vcpu-2768gb"),
    ("gpu-b200-sxm", "us-central1", "us-central1-b", "1gpu-20vcpu-224gb"),
    ("gpu-h100-sxm", "eu-north1", "fabric-2", "1gpu-16vcpu-200gb"),
]
_TYPE_COLOR = {
    "drop": "red",
    "unusual_low": "orange",
    "unusual_high": "purple",
    "spike": "green",
    "level_shift": "blue",
}


def _recommendations(metrics: pd.DataFrame) -> pd.DataFrame:
    """Best targeted detector per anomaly type (rank by recall, then precision)."""
    rows = []
    for kind in TARGETS:
        sub = metrics[(metrics["anomaly_type"] == kind) & metrics["targeted"]]
        if sub.empty:
            continue
        best = sub.sort_values(["recall", "precision"], ascending=False).iloc[0]
        rows.append(
            {
                "anomaly_type": kind,
                "recommended_detector": best["detector"],
                "recall": round(best["recall"], 2),
                "precision": round(best["precision"], 2),
                "ap": round(best["ap"], 2),
            }
        )
    return pd.DataFrame(rows)


def _plot_example(platform, region, fabric, preset, path: Path) -> bool:
    s = load_series(platform, region, fabric, preset)
    if s.empty:
        return False
    e = ensemble(s, min_votes=1)
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.plot(s.index, s["available"], color="#444", lw=0.9, label="available")
    fired = e[e["flag"]]
    for atype, grp in fired.groupby("anomaly_type"):
        ax.scatter(
            grp.index, s.loc[grp.index, "available"], s=22,
            color=_TYPE_COLOR.get(atype, "black"), label=atype, zorder=3,
        )
    ax.set_title(config_key(platform, region, fabric, preset), fontsize=9)
    ax.legend(fontsize=7, ncol=6, loc="upper right")
    ax.set_ylabel("available VMs")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


def _real_data_summary():
    series = load_all_series()
    per_config, all_flags = [], []
    for key, s in series.items():
        e = ensemble(s, min_votes=2)  # >=2 detectors agree -> higher-confidence
        fired = e[e["flag"]]
        per_config.append({"config": key, "points": len(s), "flags": int(len(fired))})
        for ts, row in fired.iterrows():
            all_flags.append(
                {
                    "config": key, "ts": ts, "consensus": round(row["consensus"], 2),
                    "votes": int(row["votes"]), "anomaly_type": row["anomaly_type"],
                    "reason": row["reason"],
                }
            )
    pc = pd.DataFrame(per_config).sort_values("flags", ascending=False)
    fl = pd.DataFrame(all_flags)
    return pc, fl


def _md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(none)_\n"
    return df.to_markdown(index=False) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("running synthetic evaluation...")
    metrics = run_evaluation()
    recs = _recommendations(metrics)

    print("scoring real series...")
    per_config, flags = _real_data_summary()

    print("plotting examples...")
    plots = []
    for platform, region, fabric, preset in EXAMPLES:
        fname = f"example_{platform}_{region}_{preset}.png".replace("|", "_")
        if _plot_example(platform, region, fabric, preset, OUT_DIR / fname):
            plots.append((config_key(platform, region, fabric, preset), fname))

    span = "n/a"
    if not flags.empty:
        span = f"{flags['ts'].min()} → {flags['ts'].max()}"

    top_flags = (
        flags.sort_values("consensus", ascending=False).head(25)
        if not flags.empty else flags
    )

    lines = [
        "# Anomaly Detection Report — Preemptible VM Availability\n",
        "Offline evaluation of the detector suite. Detectors are validated by "
        "**injecting known anomalies into synthetic clean series** (no ground-truth "
        "labels exist in the real data yet), then scored with a ±10-min match "
        "tolerance.\n",
        "> **Reading the metrics:** each synthetic trial injects a *single* anomaly "
        "into a 7-day (2016-point) series, so **precision is pessimistic** (one stray "
        "flag drops it sharply). **Recall** (did we catch the injected anomaly) and "
        "**AP** (ranking quality) are the meaningful numbers.\n",
        "## Recommended detector per anomaly type\n",
        _md_table(recs),
        "## Full synthetic-evaluation metrics\n",
        "`*` = detector expected to be responsible for that anomaly type.\n",
        _md_table(
            metrics.assign(
                precision=metrics["precision"].round(2),
                recall=metrics["recall"].round(2),
                ap=metrics["ap"].round(2),
            )
        ),
        "## Real-data flags (ensemble, ≥2 votes = higher confidence)\n",
        f"Data span: {span}\n",
        "### Flags per config\n",
        _md_table(per_config),
        "### Top 25 flags by consensus score\n",
        _md_table(
            top_flags.assign(ts=top_flags["ts"].astype(str)) if not top_flags.empty
            else top_flags
        ),
        "## Example detections\n",
    ]
    for title, fname in plots:
        lines.append(f"**{title}**\n\n![{title}]({fname})\n")

    report_path = OUT_DIR / "anomaly_report.md"
    report_path.write_text("\n".join(lines))
    print(f"\nwrote {report_path}  (+ {len(plots)} plots in {OUT_DIR})")


if __name__ == "__main__":
    main()

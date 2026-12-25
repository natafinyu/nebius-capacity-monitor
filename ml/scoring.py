"""Live anomaly scoring: run the ensemble over recent history and persist flags.

Called by the collector after each poll (`--once`, scores only the newest point
per config so each timestamp is scored exactly once) or manually for a one-shot
backfill of all historical flags (`--backfill`).

Anomalies are written to a date-partitioned parquet dataset, mirroring the
capacity dataset layout:
    <ANOMALIES_DIR>/date=YYYY-MM-DD/part-<epoch_ms>.parquet
"""
from __future__ import annotations

import argparse
import logging
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from analysis.query import DATA_GLOB  # noqa: E402
from ml.dataset import load_all_series  # noqa: E402
from ml.detectors.ensemble import ensemble  # noqa: E402

log = logging.getLogger("nebius_capacity.scoring")

VM_TYPE = "preemptible"
MIN_VOTES = int(os.environ.get("ANOMALY_MIN_VOTES", "2"))
WINDOW_DAYS = float(os.environ.get("ANOMALY_WINDOW_DAYS", "14"))
ANOMALIES_DIR = Path(os.environ.get("ANOMALIES_DIR", "./data/anomalies"))
# The capacity API refreshes each metric only every ~15-25 min but we poll every
# 5 min, so raw readings repeat ~4-5x. Scoring the repeats as independent points
# makes a config look artificially stable and then flags the real change. Treat
# only genuine (new effective_at) non-STALE readings as observations. Env-off to
# reproduce legacy behaviour.
DEDUPE_READINGS = os.environ.get("ANOMALY_DEDUPE_READINGS", "1") != "0"
DROP_STALE = os.environ.get("ANOMALY_DROP_STALE", "1") != "0"

SCHEMA = pa.schema(
    [
        ("snapshot_ts", pa.timestamp("us", tz="UTC")),
        ("date", pa.string()),
        ("platform", pa.string()),
        ("region", pa.string()),
        ("fabric", pa.string()),
        ("preset_name", pa.string()),
        ("vm_type", pa.string()),
        ("available", pa.float64()),
        ("consensus", pa.float64()),
        ("votes", pa.int32()),
        ("anomaly_type", pa.string()),
        ("reason", pa.string()),
        ("detectors", pa.string()),
    ]
)


def _fabric_str(v) -> str | None:
    import pandas as pd

    return None if (v is None or (isinstance(v, float) and pd.isna(v))) else str(v)


def _rows_for_series(s, e, only_latest: bool) -> list[dict]:
    a = s.attrs
    flagged = e[e["flag"]]
    if only_latest:
        last_ts = e.index[-1]
        flagged = flagged.loc[[last_ts]] if last_ts in flagged.index else flagged.iloc[0:0]
    rows = []
    for ts, row in flagged.iterrows():
        rows.append(
            {
                "snapshot_ts": ts.to_pydatetime(),
                "date": ts.strftime("%Y-%m-%d"),
                "platform": a.get("platform"),
                "region": a.get("region"),
                "fabric": _fabric_str(a.get("fabric")),
                "preset_name": a.get("preset_name"),
                "vm_type": VM_TYPE,
                "available": float(row["available"]),
                "consensus": float(row["consensus"]),
                "votes": int(row["votes"]),
                "anomaly_type": row["anomaly_type"],
                "reason": row["reason"],
                "detectors": row["detectors"],
            }
        )
    return rows


_STRING_FIELDS = {
    "date", "platform", "region", "fabric", "preset_name",
    "vm_type", "anomaly_type", "reason", "detectors",
}


def _write(rows: list[dict], anomalies_dir: Path) -> int:
    if not rows:
        return 0
    import pandas as pd

    df = pd.DataFrame(rows)
    written = 0
    for date_str, grp in df.groupby("date"):
        part_dir = anomalies_dir / f"date={date_str}"
        part_dir.mkdir(parents=True, exist_ok=True)
        epoch_ms = int(grp["snapshot_ts"].max().timestamp() * 1000)
        path = part_dir / f"part-{epoch_ms}.parquet"
        records = grp.to_dict("records")
        for r in records:  # keep string columns as str/None (avoid NaN floats)
            for k in _STRING_FIELDS:
                v = r.get(k)
                r[k] = None if (v is None or (isinstance(v, float) and pd.isna(v))) else str(v)
        table = pa.Table.from_pylist(records, schema=SCHEMA)
        pq.write_table(table, path, compression="zstd")
        written += len(grp)
    return written


def score(
    glob: str | None = None,
    anomalies_dir: Path | None = None,
    min_votes: int = MIN_VOTES,
    window_days: float = WINDOW_DAYS,
    only_latest: bool = True,
) -> int:
    """Score configs and persist flagged anomalies. Returns rows written."""
    glob = glob or DATA_GLOB
    anomalies_dir = anomalies_dir or ANOMALIES_DIR
    series = load_all_series(
        VM_TYPE,
        glob,
        window_days=window_days,
        dedupe_readings=DEDUPE_READINGS,
        drop_stale=DROP_STALE,
    )
    all_rows: list[dict] = []
    for s in series.values():
        try:
            e = ensemble(s, min_votes=min_votes)
        except Exception:  # noqa: BLE001 - one bad series shouldn't stop scoring
            log.exception("ensemble failed for %s", s.attrs)
            continue
        all_rows.extend(_rows_for_series(s, e, only_latest))
    n = _write(all_rows, anomalies_dir)
    log.info(
        "scored %d configs -> %d anomaly rows written (min_votes=%d, latest_only=%s)",
        len(series), n, min_votes, only_latest,
    )
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description="Anomaly scoring")
    parser.add_argument(
        "--backfill",
        action="store_true",
        help="score ALL historical flags (not just the newest point)",
    )
    parser.add_argument("--min-votes", type=int, default=MIN_VOTES)
    parser.add_argument("--window-days", type=float, default=WINDOW_DAYS)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    score(
        min_votes=args.min_votes,
        window_days=args.window_days,
        only_latest=not args.backfill,
    )


if __name__ == "__main__":
    main()

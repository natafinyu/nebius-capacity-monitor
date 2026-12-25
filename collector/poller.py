"""Poll the Nebius capacity API and persist snapshots.

Usage:
    python -m collector.poller --once        # single poll, exit
    python -m collector.poller               # loop forever at POLL_INTERVAL_SEC
"""
import argparse
import logging
import sys
import time
from datetime import datetime, timezone

from . import config
from .nebius_client import NebiusCLIError, fetch_resource_advice
from .transform import flatten
from .writer import compact_partitions, write_snapshot

log = logging.getLogger("nebius_capacity.poller")


def _score_anomalies() -> None:
    """Score the newest snapshot for anomalies. Never breaks the poll loop."""
    try:
        from ml.scoring import score

        glob = str(config.DATASET_DIR / "**" / "*.parquet")
        n = score(glob=glob, anomalies_dir=config.ANOMALIES_DIR, only_latest=True)
        if n:
            log.info("anomaly scoring: %d new anomaly rows", n)
    except Exception:  # noqa: BLE001 - scoring must not affect collection
        log.exception("anomaly scoring failed (collection unaffected)")


def _compact() -> None:
    """Merge past days' per-poll files. Never breaks the poll loop."""
    for d in (config.DATASET_DIR, config.ANOMALIES_DIR):
        try:
            compact_partitions(d)
        except Exception:  # noqa: BLE001 - compaction must not affect collection
            log.exception("compaction failed for %s (collection unaffected)", d)


def poll_once() -> int:
    """Run one poll cycle. Returns the number of rows written."""
    snapshot_ts = datetime.now(timezone.utc)
    items = fetch_resource_advice()
    rows = flatten(items, snapshot_ts)
    write_snapshot(rows, snapshot_ts)
    log.info("poll complete: %d items -> %d rows", len(items), len(rows))
    if config.ANOMALY_SCORING_ENABLED:
        _score_anomalies()
    _compact()
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Nebius GPU capacity poller")
    parser.add_argument(
        "--once", action="store_true", help="poll a single time and exit"
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=config.POLL_INTERVAL_SEC,
        help="seconds between polls (loop mode)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.once:
        try:
            poll_once()
        except NebiusCLIError as e:
            log.error("poll failed: %s", e)
            sys.exit(1)
        return

    log.info(
        "starting poller: interval=%ss tenant=%s data=%s",
        args.interval,
        config.TENANT_ID,
        config.DATASET_DIR,
    )
    while True:
        start = time.monotonic()
        try:
            poll_once()
        except NebiusCLIError as e:
            log.error("poll failed (retrying next interval): %s", e)
        except Exception:  # noqa: BLE001 - keep the loop alive on any error
            log.exception("unexpected error during poll")
        sleep_for = max(0.0, args.interval - (time.monotonic() - start))
        time.sleep(sleep_for)


if __name__ == "__main__":
    main()

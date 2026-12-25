"""Write snapshot rows to a hive-partitioned parquet dataset.

Layout: <DATASET_DIR>/date=YYYY-MM-DD/part-<epoch_ms>.parquet
One file per poll (parquet is immutable; this is the standard append pattern).
"""
import logging
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from . import config

log = logging.getLogger(__name__)

SCHEMA = pa.schema(
    [
        ("snapshot_ts", pa.timestamp("us", tz="UTC")),
        ("date", pa.string()),
        ("region", pa.string()),
        ("fabric", pa.string()),
        ("platform", pa.string()),
        ("preset_name", pa.string()),
        ("vcpu_count", pa.int32()),
        ("memory_gib", pa.int32()),
        ("gpu_count", pa.int32()),
        ("gpu_memory_gb", pa.int32()),
        ("vm_type", pa.string()),
        ("available", pa.int32()),
        ("limit", pa.int32()),
        ("availability_level", pa.string()),
        ("data_state", pa.string()),
        ("effective_at", pa.timestamp("us", tz="UTC")),
    ]
)


def write_snapshot(rows: list[dict], snapshot_ts: datetime) -> Path | None:
    if not rows:
        log.warning("no rows to write for snapshot %s", snapshot_ts.isoformat())
        return None

    date_str = snapshot_ts.strftime("%Y-%m-%d")
    part_dir = config.DATASET_DIR / f"date={date_str}"
    part_dir.mkdir(parents=True, exist_ok=True)

    epoch_ms = int(snapshot_ts.timestamp() * 1000)
    path = part_dir / f"part-{epoch_ms}.parquet"

    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    pq.write_table(table, path, compression="zstd")
    log.info("wrote %d rows -> %s", len(rows), path)
    return path


def compact_partitions(dataset_dir: Path, keep_today: bool = True) -> int:
    """Merge each past day's per-poll files into one file.

    One file per poll means ~288 files/day; every DuckDB glob has to open all of
    them, which gets slow and memory-hungry within weeks. Today's partition is
    left alone (still being written). Returns the number of partitions compacted.
    """
    if not dataset_dir.exists():
        return 0
    today = f"date={datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
    compacted = 0
    for part_dir in sorted(dataset_dir.glob("date=*")):
        if keep_today and part_dir.name >= today:
            continue
        files = sorted(part_dir.glob("*.parquet"))
        if len(files) <= 1:
            continue
        tables = [pq.read_table(f) for f in files]
        table = pa.concat_tables(tables, promote_options="default")
        # Write under a non-.parquet name so readers never see a partial file,
        # then swap it in and drop the originals.
        tmp = part_dir / "compacted.tmp"
        pq.write_table(table, tmp, compression="zstd")
        tmp.rename(part_dir / f"{files[0].stem}-compacted.parquet")
        for f in files:
            f.unlink()
        compacted += 1
        log.info("compacted %d files -> 1 in %s", len(files), part_dir)
    return compacted

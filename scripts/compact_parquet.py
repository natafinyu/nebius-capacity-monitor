"""Compact per-poll parquet parts into one file per finished day.

The collector writes one small file per poll (~288/day), so after a few months
every dashboard query globs tens of thousands of files. This merges each past
`date=YYYY-MM-DD/` partition into a single `part-<max_epoch>-compact.parquet`.
Today's partition (UTC) is left alone because the collector is still writing it.

Usage: python scripts/compact_parquet.py [DATA_ROOT] [--dry-run]
"""
from __future__ import annotations

import datetime as dt
import os
import sys
from pathlib import Path

import duckdb

DATASETS = ("gpu_capacity", "anomalies")


def _count(files: list[str]) -> int:
    return duckdb.sql(
        "SELECT count(*) FROM read_parquet($files, union_by_name=true, hive_partitioning=false)",
        params={"files": files},
    ).fetchone()[0]


def compact_day(day_dir: Path, dry_run: bool) -> tuple[int, int]:
    parts = sorted(str(p) for p in day_dir.glob("*.parquet"))
    if len(parts) <= 1:
        return 0, 0
    if dry_run:
        return len(parts), 0
    max_epoch = max(Path(p).stem.split("-")[1] for p in parts)
    tmp = day_dir / ".compact.tmp"
    final = day_dir / f"part-{max_epoch}-compact.parquet"
    duckdb.sql(
        f"""
        COPY (
            SELECT * FROM read_parquet($files, union_by_name=true, hive_partitioning=false)
        ) TO '{tmp}' (FORMAT parquet, COMPRESSION zstd)
        """,
        params={"files": parts},
    )
    rows = _count(parts)
    if _count([str(tmp)]) != rows:
        tmp.unlink()
        raise RuntimeError(f"row count mismatch in {day_dir}; left originals untouched")
    os.replace(tmp, final)
    for p in parts:
        if p != str(final):
            os.remove(p)
    return len(parts), rows


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dry_run = "--dry-run" in sys.argv
    root = Path(args[0] if args else "data")
    today = f"date={dt.datetime.now(dt.timezone.utc).date().isoformat()}"
    for ds in DATASETS:
        for day_dir in sorted((root / ds).glob("date=*")):
            if day_dir.name >= today:
                continue
            n, rows = compact_day(day_dir, dry_run)
            if n:
                print(f"{ds}/{day_dir.name}: {n} files -> 1 ({rows} rows)", flush=True)


if __name__ == "__main__":
    main()

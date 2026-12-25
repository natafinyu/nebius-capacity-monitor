"""Runtime configuration, all overridable via environment variables."""
import os
from pathlib import Path

# Tenant NID (from the console URL: console.nebius.com/<tenant>/capacity-dashboard).
TENANT_ID = os.environ.get("NEBIUS_TENANT_ID", "tenant-REPLACE_ME")

# Seconds between polls when running the continuous loop.
POLL_INTERVAL_SEC = int(os.environ.get("POLL_INTERVAL_SEC", "300"))

# Where parquet snapshots are written.
DATA_DIR = Path(os.environ.get("DATA_DIR", "./data"))
DATASET_DIR = DATA_DIR / "gpu_capacity"
ANOMALIES_DIR = DATA_DIR / "anomalies"

# Live anomaly scoring: run the ML ensemble after each poll and persist flags.
ANOMALY_SCORING_ENABLED = os.environ.get("ANOMALY_SCORING_ENABLED", "1") == "1"

# Optional named nebius CLI profile; if unset the CLI default profile is used.
NEBIUS_PROFILE = os.environ.get("NEBIUS_PROFILE") or None

# Path/name of the nebius CLI binary.
NEBIUS_CLI = os.environ.get("NEBIUS_CLI", "nebius")

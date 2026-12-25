# Nebius GPU Capacity Monitor

Polls the [Nebius Capacity Dashboard](https://console.nebius.com/)
data on a schedule and stores every snapshot as parquet, so you can track GPU
availability over time — in particular **when preemptible capacity appears and
how long it lasts** per platform / region / fabric / preset.

Data source: the official `ResourceAdviceService` (`capacity-advisor.billing-cpl`),
via the `nebius` CLI:

```bash
nebius capacity resource-advice list --parent-id <tenant> --format json
```

Each item reports `region`, `fabric`, `platform`, `preset` (vCPU/mem/GPU), GPU
memory, and per-VM-type availability for **on_demand**, **preemptible**, and
**reserved** — each with `available`, `limit`, `availability_level`
(HIGH/MEDIUM/LOW/LIMIT_REACHED/UNKNOWN), `data_state` (FRESH/STALE/UNKNOWN) and
`effective_at`.

## Components

| Path | What it does |
|---|---|
| `collector/poller.py` | Polls every `POLL_INTERVAL_SEC` (default 300s), writes one parquet file per poll |
| `collector/nebius_client.py` | Shells out to the `nebius` CLI (with retry/backoff) |
| `collector/transform.py` | Flattens API items to long-format rows (one per vm_type) |
| `collector/writer.py` | Writes hive-partitioned parquet (`date=YYYY-MM-DD/part-<epoch_ms>.parquet`) |
| `analysis/query.py` | DuckDB queries: latest snapshot, availability windows, longevity |
| `dashboard/app.py` | Streamlit dashboard (live table + trends + longevity) |

## Data layout

```
data/gpu_capacity/date=2026-07-01/part-1782907200000.parquet
```
One file per poll. Query the whole set with a glob: `data/gpu_capacity/**/*.parquet`.

## 1. Authenticate the nebius CLI (prerequisite)

The Capacity API requires a Nebius profile. Pick one:

**A) Your user login (quickest, for local testing)**
```bash
export PATH="$HOME/.nebius/bin:$PATH"
nebius profile create        # interactive: opens browser, pick tenant
```

**B) Service account key (recommended for unattended EC2 runs)**

After doing (A) once as an admin user, create a dedicated read-only service
account and its key with the helper script:
```bash
./scripts/setup_service_account.sh
# -> writes ./secrets/nebius-sa-credentials.json and verifies capacity read
# If capacity read is denied, re-run with more access:
#   GROUP_NAME=editors ./scripts/setup_service_account.sh
```
This key file (not your login) is what the Docker containers and EC2 use.

Verify:
```bash
nebius capacity resource-advice list --parent-id tenant-REPLACE_ME --format json | head
```
> If this errors with a permissions/scope message, the Capacity API (preview)
> may not be enabled for your token yet — contact Nebius support / your AE.

## 2. Run locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export NEBIUS_TENANT_ID=tenant-REPLACE_ME  # enter your tenant ID

# one-shot poll
python -m collector.poller --once

# inspect
python -m analysis.query latest
python -m analysis.query longevity

# continuous loop (every 5 min)
python -m collector.poller

# dashboard (separate terminal) -> http://localhost:8501
streamlit run dashboard/app.py
```

## 3. Run with Docker Compose (local or EC2)

The image installs the `nebius` CLI. The collector's entrypoint builds its CLI
profile at startup from the mounted service-account key — so you only mount one
JSON file (no host-absolute paths to worry about).

```bash
./scripts/setup_service_account.sh      # -> ./secrets/nebius-sa-credentials.json
cp .env.example .env                     # edit .env and set NEBIUS_TENANT_ID before starting

docker compose up -d --build             # collector loops; dashboard on :8501
docker compose logs -f collector
```

Parquet history is written to `./data` (bind-mounted) so it survives restarts.

## 4. Deploy on EC2

Example host: `your-server.example.com` (`ubuntu`, key `~/.ssh/your-key.pem`).

```bash
# from your Mac, in this project dir:
rsync -az -e "ssh -i ~/.ssh/your-key.pem" \
  --exclude data --exclude .venv --exclude secrets \
  ./ ubuntu@your-server.example.com:/home/ubuntu/nebius-capacity-monitor/

# copy ONLY the SA key to the box (never commit it):
scp -i ~/.ssh/your-key.pem ./secrets/nebius-sa-credentials.json \
  ubuntu@your-server.example.com:/home/ubuntu/nebius-capacity-monitor/secrets/

ssh -i ~/.ssh/your-key.pem ubuntu@your-server.example.com
cd /home/ubuntu/nebius-capacity-monitor
cp .env.example .env        # edit .env and set NEBIUS_TENANT_ID before starting
sudo docker compose up -d --build
sudo docker compose logs -f collector
```

Keep the dashboard internal, or expose `8501` behind your existing reverse proxy.
Back up `./data` periodically to retain history.

## Notes
- Long format (one row per snapshot × config × vm_type) makes availability-window
  analysis straightforward and keeps files tiny (~a few KB/poll).
- The collector loop keeps running through transient CLI errors and retries the
  next interval; individual calls retry 3× with backoff.

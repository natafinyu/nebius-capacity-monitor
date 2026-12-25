# Nebius GPU Capacity Monitor

**where can i get spot GPUs on Nebius right now?**

say you need 8 H100s for a training run and your usual region is full. do you wait, switch regions, or try a different GPU? i built this dashboard to make that decision easier.

it brings together **every GPU type, region, fabric and VM size that Nebius reports for your tenant**. spot (called `preemptible` in Nebius) is the first place i’d look for a job that can handle interruptions. you can see where the most spot capacity is available, then compare it with on-demand and reserved capacity in the same dashboard.

## what you can learn

- **where to launch** — filter by GPU and region, then check the available VM count for the exact size you need. if your job needs 8 GPUs on one machine, look for an 8-GPU preset. eight separate 1-GPU VMs won’t do the same job.
- **when to check back** — compare availability by hour and day of the week. if you can move a batch job by a few hours, see when capacity has opened up most often.
- **how quickly to act** — look at past windows of availability. does capacity usually disappear by the next poll, or do you have time to finish setting up?
- **what changed** — follow trends and flag unusual drops in capacity across the configurations you care about.

the collector takes a snapshot every five minutes by default. you can use the first snapshot right away. let it run for a few weeks to see recurring patterns.

check the timestamp before you launch. availability reflects your tenant’s quota and the latest poll. an open window tells you how long capacity was available to request, not how long a running spot VM will survive.

## get started

clone the repo, [connect your Nebius account](#1-authenticate-the-nebius-cli-prerequisite) and [run locally](#2-run-locally). you can also [use Docker Compose](#3-run-with-docker-compose-local-or-ec2). the dashboard runs on your infrastructure and reads your own snapshots.

```bash
git clone https://github.com/natafinyu/nebius-capacity-monitor.git
cd nebius-capacity-monitor
```

## how it works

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
Older partitions are compacted automatically. Query the whole set with a glob: `data/gpu_capacity/**/*.parquet`.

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
pip install -r requirements.txt -r requirements-scoring.txt
export NEBIUS_TENANT_ID=tenant-REPLACE_ME  # enter your tenant ID

# one-shot poll
python -m collector.poller --once

# inspect
python -m analysis.query latest
python -m analysis.query longevity

# continuous loop (every 5 min)
python -m collector.poller

# dashboard (separate terminal) -> http://localhost:8501
source .venv/bin/activate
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

Open http://127.0.0.1:8501/nebius/ for the Docker dashboard.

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


## contributing

found a pattern worth tracking or a GPU configuration that doesn’t show up correctly? open an issue or send a pull request. please remove tenant IDs, credentials and private capacity data from examples.

## license

[MIT](LICENSE) © 2026 Matan Nataf

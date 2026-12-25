# ML Anomaly-Detection Workflow (offline)

Detects anomalies in preemptible VM `available` counts: **sudden drops/preemption,
unusual-for-time, sustained level shifts, and spikes**. Offline analysis/backtest
only — no live scoring or alerting (see "Productionizing" below).

## Install & run
```bash
source .venv/bin/activate
pip install -r requirements-ml.txt          # scikit-learn, statsmodels, ruptures, matplotlib, tabulate
# refresh local data from EC2 first if needed:
#   rsync -az -e "ssh -i ~/.ssh/your-key.pem" ubuntu@your-server.example.com:/home/ubuntu/nebius-capacity-monitor/data/ ./data/

python -m ml.dataset        # sanity: list clean per-config series
python -m ml.evaluate       # synthetic-injection metrics (P/R/AP per detector & type)
python -m ml.report         # -> ml/report_output/anomaly_report.md + example plots
```

## Layout
- `dataset.py` — parquet → regular 5-min per-config series (gap/STALE handling).
- `features.py` — deltas, rolling robust stats, seasonal baseline + residual z, time encodings.
- `detectors/` — one anomaly type each, shared `Detector.score()` interface:
  - `seasonal_zscore` → unusual-for-time & spikes · `drop_detector` → drops/preemption
  - `level_shift` (ruptures PELT) → regime shifts · `iforest` (IsolationForest) → multivariate
  - `stl_residual` (STL) → seasonal outliers · `ensemble` → rank-normalized consensus + votes
- `evaluate.py` — synthetic anomaly injection, matched P/R/AP metrics, rolling backtest.
- `report.py` — metrics + detector recommendations + real-data flags + plots.

## How detectors were validated
No ground-truth labels exist yet, so quality is measured by **injecting known
anomalies into synthetic clean series** and scoring detections (±10-min tolerance).
Headline results: DropDetector nails drops (P=R=1.0), LevelShift catches shifts
(R=1.0), seasonal-z gives full recall on time/spike anomalies, IsolationForest is
the best ranker (highest AP) → strong ensemble contributor. Precision is
pessimistic by construction (one injected anomaly per 2016-point series); recall +
AP + the ≥2-vote consensus are the meaningful signals.

## Data reality
~2.5 days of history so far. Seasonal/STL detectors auto-gate until ≥2 daily
cycles exist and sharpen as history grows — re-run weekly.

## Productionizing later (not built)
The `Detector.score()` interface is pure and reusable in a streaming loop: score
each new snapshot → write an `anomalies` parquet → surface on a dashboard tab /
push alerts. The ensemble's ≥2-vote consensus is a sensible alert trigger.

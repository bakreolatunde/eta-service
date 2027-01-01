# ETA Prediction Service

Predict trip duration from pickup/dropoff and time features, then serve, deploy and monitor the model.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
make install      # editable install + dev tools + pre-commit hooks
make test         # pytest
make lint         # ruff
```

## Layout

| Path | Purpose |
|---|---|
| `src/eta_service/` | features, training, serving |
| `tests/` | unit tests |
| `notebooks/` | exploration only |
| `configs/` | training configs |
| `data/` | local data (git-ignored) |

## Results

Baselines, scored on the validation month (Feb 2024). Train is Jan, test is Mar and untouched.

| Baseline | MAE (s) |
|---|---|
| Global median | 474.6 |
| Median by pickup zone and hour | 401.1 |



## Results

Scored on the validation month (Feb 2024). Train is Jan; test is Mar and untouched.

| Model | MAE (s) | P90 abs error (s) |
|---|---|---|
| Global median | 474.6 | 1056.0 |
| Median by pickup zone and hour | 401.1 | 881.0 |
| **LightGBM v1** | **203.2** | **428.5** |

![MLflow run comparison](docs/mlflow_runs.png)


**Experiment: route history.** Adding each route's median January duration moved MAE from 203.2 s to 202.9 s.
I left it out, since the gain doesn't justify serving an extra lookup table.

## Where the model struggles

- MAE rises with distance (158 s at 0-2 km, 433 s at 10+ km), but relative error is worst for
  same-zone trips, because centroid distance is 0 for all of them.
- Bronx and Brooklyn pickups (about 1% of trips) have far higher error than Manhattan
  (736 s and 513 s vs 187 s).
- The model tends to under-predict. A quantile objective is a candidate fix.

Full breakdown: [reports/evaluation.md](reports/evaluation.md)

## Performance

Load test: 1,000 identical requests, concurrency 10, Docker on a Windows laptop.

| Log write strategy | p50 (ms) | p95 (ms) | p99 (ms) | Requests/s |
|---|---|---|---|---|
| Write inside each request | 73.4 | 851.3 | 2062.2 | 50 |
| + SQLite WAL mode | 36.5 | 846.7 | 2177.5 | 60 |
| **Background writer thread** | **56.0** | **74.5** | **125.0** | **173** |

Switching logging off showed that the SQLite write caused the slow tail. WAL mode did not fix it,
so requests now queue rows for a single writer thread. Trade-off: rows still queued are lost
if the service crashes.

## Progress

- [x] Week 0: setup
- [x] Week 1: baseline
- [x] Week 2: features + MLflow
- [x] Week 3: reproducible training
- [x] Week 4: serving
- [ ] Week 5: deploy + CI/CD
- [ ] Week 6: monitoring + write-up

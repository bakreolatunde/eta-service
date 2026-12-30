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

## Progress

- [x] Week 0: setup
- [x] Week 1: baseline
- [ ] Week 2: features + MLflow
- [ ] Week 3: reproducible training
- [ ] Week 4: serving
- [ ] Week 5: deploy + CI/CD
- [ ] Week 6: monitoring + write-up

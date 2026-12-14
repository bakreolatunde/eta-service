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

Baseline MAE: _TBD (Week 1)_

## Progress

- [x] Week 0: setup
- [ ] Week 1: baseline
- [ ] Week 2: features + MLflow
- [ ] Week 3: reproducible training
- [ ] Week 4: serving
- [ ] Week 5: deploy + CI/CD
- [ ] Week 6: monitoring + write-up

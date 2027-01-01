import json
import sqlite3

import lightgbm as lgb
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from eta_service.features import build_features
from eta_service.serve import app

TRIP = {"pickup_datetime": "2024-02-05T08:30:00", "pickup_zone": 1, "dropoff_zone": 2}


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Run the API against a tiny throwaway model, so tests need no real data."""
    centroids = pd.DataFrame({"LocationID": [1, 2], "lat": [40.7, 40.8], "lon": [-74.0, -73.9]})
    centroids.to_csv(tmp_path / "centroids.csv", index=False)
    trips = pd.DataFrame(
        {
            "tpep_pickup_datetime": pd.date_range("2024-01-01", periods=200, freq="h"),
            "PULocationID": [1, 2] * 100,
            "DOLocationID": [2, 1] * 100,
        }
    )
    data = lgb.Dataset(build_features(trips, centroids), label=[600, 900] * 100)
    lgb.train({"objective": "mae", "verbose": -1}, data, 5).save_model(tmp_path / "model.txt")
    (tmp_path / "metadata.json").write_text(json.dumps({"version": "test"}))
    monkeypatch.setenv("ETA_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("ETA_CENTROIDS", str(tmp_path / "centroids.csv"))
    monkeypatch.setenv("ETA_LOG_DB", str(tmp_path / "log.db"))
    with TestClient(app) as test_client:
        yield test_client


def test_health_and_version(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/version").json() == {"version": "test"}


def test_predict_returns_eta_and_logs_it(client, tmp_path):
    response = client.post("/predict", json=TRIP)
    assert response.status_code == 200
    assert response.json()["eta_seconds"] > 0
    client.app.state.log.flush()  # the write happens in the background
    db = sqlite3.connect(tmp_path / "log.db")
    assert db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 1
    db.close()


def test_bad_input_is_rejected(client):
    assert client.post("/predict", json=TRIP | {"pickup_zone": 999}).status_code == 422
    with_timezone = TRIP | {"pickup_datetime": "2024-02-05T08:30:00Z"}
    assert client.post("/predict", json=with_timezone).status_code == 422

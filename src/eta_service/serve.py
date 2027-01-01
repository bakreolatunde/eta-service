"""FastAPI service for the ETA model.

Run from the project root:  uvicorn eta_service.serve:app --reload
"""

import json
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, NaiveDatetime

from eta_service.config import ROOT
from eta_service.features import build_features
from eta_service.prediction_log import PredictionLog
from eta_service.zones import CENTROIDS_PATH, load_zone_centroids


class TripRequest(BaseModel):
    pickup_datetime: NaiveDatetime = Field(description="New York local time, without a timezone")
    pickup_zone: int = Field(ge=1, le=263)
    dropoff_zone: int = Field(ge=1, le=263)


class Prediction(BaseModel):
    eta_seconds: float
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load everything once at startup, not on every request."""
    model_dir = Path(os.getenv("ETA_MODEL_DIR", ROOT / "model"))
    app.state.model = lgb.Booster(model_file=str(model_dir / "model.txt"))
    app.state.metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    app.state.centroids = load_zone_centroids(os.getenv("ETA_CENTROIDS", CENTROIDS_PATH))
    log_db = Path(os.getenv("ETA_LOG_DB", ROOT / "data" / "predictions.db"))
    app.state.log = PredictionLog(log_db)
    yield
    app.state.log.close()  # save anything still queued before shutting down


app = FastAPI(title="ETA Prediction Service", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/version")
def version(request: Request):
    return request.app.state.metadata


@app.post("/predict")
def predict(trip: TripRequest, request: Request) -> Prediction:
    state = request.app.state
    row = pd.DataFrame(
        {
            "tpep_pickup_datetime": [pd.Timestamp(trip.pickup_datetime)],
            "PULocationID": [trip.pickup_zone],
            "DOLocationID": [trip.dropoff_zone],
        }
    )
    features = build_features(row, state.centroids)
    # One thread per request: concurrent requests then don't fight over CPU cores
    eta = float(state.model.predict(features, num_threads=1)[0])
    result = Prediction(eta_seconds=round(eta, 1), model_version=state.metadata["version"])
    state.log.add(
        (
            datetime.now(UTC).isoformat(),
            trip.pickup_datetime.isoformat(),
            trip.pickup_zone,
            trip.dropoff_zone,
            result.eta_seconds,
            result.model_version,
        )
    )
    return result

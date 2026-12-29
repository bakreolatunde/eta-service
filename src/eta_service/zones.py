"""Taxi-zone reference data."""

from pathlib import Path

import pandas as pd

CENTROIDS_PATH = Path(__file__).resolve().parents[2] / "reference" / "zone_centroids.csv"


def load_zone_centroids(path=CENTROIDS_PATH) -> pd.DataFrame:
    """Columns: LocationID, lat, lon, Borough, Zone (lat/lon are NaN for unmapped zones)."""
    return pd.read_csv(path)

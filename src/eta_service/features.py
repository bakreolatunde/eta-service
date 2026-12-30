"""Feature engineering shared by training and serving."""

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0088
ZONE_DTYPE = pd.CategoricalDtype(categories=range(1, 266))  # same codes in training and serving
FEATURE_COLUMNS = [
    "PULocationID",
    "DOLocationID",
    "zone_dist_km",
    "hour",
    "day_of_week",
    "is_weekend",
]


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two points (scalars or arrays)."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = phi2 - phi1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def add_zone_distance(df, centroids):
    """Add zone_dist_km: distance between pickup and dropoff zone centroids.

    Same-zone trips get 0, and zones without a centroid get NaN.
    """
    lat = centroids.set_index("LocationID")["lat"]
    lon = centroids.set_index("LocationID")["lon"]
    out = df.copy()
    out["zone_dist_km"] = haversine_km(
        out["PULocationID"].map(lat),
        out["PULocationID"].map(lon),
        out["DOLocationID"].map(lat),
        out["DOLocationID"].map(lon),
    )
    return out


def build_features(df, centroids):
    """Turn raw trips (pickup time, pickup zone, dropoff zone) into model inputs."""
    out = add_zone_distance(df, centroids)
    pickup = out["tpep_pickup_datetime"]
    out["hour"] = pickup.dt.hour
    out["day_of_week"] = pickup.dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    for col in ("PULocationID", "DOLocationID"):
        out[col] = out[col].astype(ZONE_DTYPE)
    return out[FEATURE_COLUMNS]

"""Feature engineering shared by training and serving."""

import numpy as np

EARTH_RADIUS_KM = 6371.0088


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

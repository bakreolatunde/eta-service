import numpy as np
import pandas as pd
import pytest

from eta_service.features import add_zone_distance


def test_add_zone_distance():
    centroids = pd.DataFrame({"LocationID": [1, 2], "lat": [0.0, 0.0], "lon": [0.0, 1.0]})
    trips = pd.DataFrame(
        {
            "PULocationID": [1, 1, 1, 3],
            "DOLocationID": [2, 1, 3, 1],  # far, same zone, unknown dropoff, unknown pickup
        }
    )
    out = add_zone_distance(trips, centroids)
    assert out.loc[0, "zone_dist_km"] == pytest.approx(111.195, rel=1e-3)
    assert out.loc[1, "zone_dist_km"] == 0
    assert np.isnan(out.loc[2, "zone_dist_km"])
    assert np.isnan(out.loc[3, "zone_dist_km"])
    assert "zone_dist_km" not in trips.columns  # input is not modified

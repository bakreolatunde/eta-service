import numpy as np
import pytest

from eta_service.features import haversine_km


def test_zero_distance():
    assert haversine_km(40.75, -73.99, 40.75, -73.99) == 0


def test_one_degree_longitude_at_equator():
    assert haversine_km(0, 0, 0, 1) == pytest.approx(111.195, rel=1e-3)


def test_symmetric_and_vectorised():
    lat1, lon1 = np.array([40.75, 40.64]), np.array([-73.99, -73.78])
    lat2, lon2 = np.array([40.64, 40.75]), np.array([-73.78, -73.99])
    out = haversine_km(lat1, lon1, lat2, lon2)
    assert out.shape == (2,)
    assert out[0] == pytest.approx(out[1])

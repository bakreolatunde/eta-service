import pandas as pd

from eta_service.features import FEATURE_COLUMNS, build_features


def test_build_features():
    centroids = pd.DataFrame({"LocationID": [1, 2], "lat": [0.0, 0.0], "lon": [0.0, 1.0]})
    trips = pd.DataFrame(
        {
            "tpep_pickup_datetime": [pd.Timestamp("2024-01-06 14:30")],  # a Saturday
            "PULocationID": [1],
            "DOLocationID": [2],
        }
    )
    out = build_features(trips, centroids)
    assert list(out.columns) == FEATURE_COLUMNS
    assert out.loc[0, ["hour", "day_of_week", "is_weekend"]].tolist() == [14, 5, 1]
    assert list(out["PULocationID"].cat.categories) == list(range(1, 266))

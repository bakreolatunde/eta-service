import numpy as np
import pandas as pd

from eta_service.route_history import out_of_fold_route_median


def test_out_of_fold_never_uses_the_rows_own_day():
    df = pd.DataFrame(
        {
            "tpep_pickup_datetime": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            "PULocationID": [1, 1, 5],
            "DOLocationID": [2, 2, 6],
            "duration_s": [100.0, 300.0, 900.0],
        }
    )
    out = out_of_fold_route_median(df)
    assert out.iloc[0] == 300
    assert out.iloc[1] == 100
    assert np.isnan(out.iloc[2])  # no other trip on this route

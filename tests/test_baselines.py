import pandas as pd
import pytest

from eta_service.baselines import (
    fit_global_median,
    fit_zone_hour_median,
    mae,
    predict_zone_hour_median,
)


def _frame(rows):
    return pd.DataFrame(rows, columns=["PULocationID", "tpep_pickup_datetime", "duration_s"])


def test_zone_hour_median_and_fallback():
    train = _frame(
        [
            (1, pd.Timestamp("2024-01-01 08:00"), 600),
            (1, pd.Timestamp("2024-01-02 08:30"), 800),
            (2, pd.Timestamp("2024-01-01 09:00"), 300),
        ]
    )
    table, fallback = fit_zone_hour_median(train)
    assert fallback == fit_global_median(train) == 600
    test = _frame(
        [
            (1, pd.Timestamp("2024-02-01 08:10"), 0),  # seen zone and hour -> 700
            (3, pd.Timestamp("2024-02-01 08:10"), 0),  # unseen zone -> fallback
        ]
    )
    preds = predict_zone_hour_median(test, table, fallback)
    assert preds.tolist() == [700.0, 600.0]


def test_mae():
    assert mae(pd.Series([10, 20]), pd.Series([12, 17])) == pytest.approx(2.5)

import pandas as pd
import pandera.pandas as pa
import pytest

from eta_service.validation import check_drop_rate, validate_raw


def _raw(**overrides):
    data = {
        "tpep_pickup_datetime": [pd.Timestamp("2024-01-01 08:00")],
        "tpep_dropoff_datetime": [pd.Timestamp("2024-01-01 08:10")],
        "PULocationID": [1],
        "DOLocationID": [2],
        "trip_distance": [1.5],
    }
    return pd.DataFrame(data | overrides)


def test_good_data_passes():
    validate_raw(_raw(), min_rows=1)


def test_bad_zone_and_missing_column_fail():
    with pytest.raises(pa.errors.SchemaErrors):
        validate_raw(_raw(PULocationID=[999]), min_rows=1)
    with pytest.raises(pa.errors.SchemaErrors):
        validate_raw(_raw().drop(columns="trip_distance"), min_rows=1)


def test_too_few_rows_fails():
    with pytest.raises(ValueError):
        validate_raw(_raw(), min_rows=2)


def test_drop_rate_limit():
    check_drop_rate({"rows_in": 100, "rows_kept": 95}, max_drop_fraction=0.10)
    with pytest.raises(ValueError):
        check_drop_rate({"rows_in": 100, "rows_kept": 80}, max_drop_fraction=0.10)

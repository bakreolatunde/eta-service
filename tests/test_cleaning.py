import pandas as pd

from eta_service.cleaning import clean_trips


def _row(pickup, minutes, miles, pu=100, do=200):
    start = pd.Timestamp(pickup)
    return {
        "tpep_pickup_datetime": start,
        "tpep_dropoff_datetime": start + pd.Timedelta(minutes=minutes),
        "trip_distance": miles,
        "PULocationID": pu,
        "DOLocationID": do,
    }


def test_clean_trips_drops_bad_rows():
    df = pd.DataFrame(
        [
            _row("2024-01-05 10:00", 15, 3.0),  # good
            _row("2024-01-05 10:00", -5, 3.0),  # negative duration
            _row("2024-01-05 10:00", 15, 0.0),  # zero distance
            _row("2024-01-05 10:00", 15, 3.0, pu=264),  # unknown zone
            _row("2023-12-31 23:00", 15, 3.0),  # outside the month
        ]
    )
    clean, report = clean_trips(df, 2024, 1)
    assert len(clean) == 1
    assert report["rows_in"] == 5
    assert report["rows_kept"] == 1

"""Fail fast when input data does not look like what the pipeline expects."""

import pandas as pd
import pandera.pandas as pa


def _datetime_column() -> pa.Column:
    return pa.Column(checks=pa.Check(pd.api.types.is_datetime64_any_dtype), nullable=False)


def _zone_column() -> pa.Column:
    return pa.Column(checks=pa.Check.in_range(1, 265), nullable=False)


# Only the columns the pipeline uses. Bad values such as negative durations
# are expected in raw data and are handled by cleaning, not rejected here.
RAW_SCHEMA = pa.DataFrameSchema(
    {
        "tpep_pickup_datetime": _datetime_column(),
        "tpep_dropoff_datetime": _datetime_column(),
        "PULocationID": _zone_column(),
        "DOLocationID": _zone_column(),
        "trip_distance": pa.Column(checks=pa.Check(pd.api.types.is_numeric_dtype), nullable=False),
    }
)


def validate_raw(df: pd.DataFrame, min_rows: int) -> None:
    if len(df) < min_rows:
        raise ValueError(f"Only {len(df)} rows, expected at least {min_rows}")
    RAW_SCHEMA.validate(df, lazy=True)  # lazy: report every problem at once


def check_drop_rate(report: dict, max_drop_fraction: float) -> None:
    dropped = 1 - report["rows_kept"] / report["rows_in"]
    if dropped > max_drop_fraction:
        raise ValueError(f"Cleaning dropped {dropped:.1%} of rows (limit {max_drop_fraction:.0%})")

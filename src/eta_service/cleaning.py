"""Row-level cleaning rules for raw TLC yellow-taxi trips."""

import pandas as pd

MIN_DURATION_S = 60
MAX_DURATION_S = 3 * 3600
MAX_DISTANCE_MI = 100
MIN_SPEED_MPH = 1
MAX_SPEED_MPH = 80
UNKNOWN_ZONES = {264, 265}  # verify against the TLC zone lookup


def add_duration(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    delta = out["tpep_dropoff_datetime"] - out["tpep_pickup_datetime"]
    out["duration_s"] = delta.dt.total_seconds()
    return out


def clean_trips(df: pd.DataFrame, year: int, month: int):
    """Apply the cleaning rules. Returns (clean_df, per-rule drop counts).

    A row can break several rules, so the per-rule counts overlap.
    trip_distance is used here to filter training rows only; it is never a model feature.
    """
    df = add_duration(df)
    pickup = df["tpep_pickup_datetime"]
    speed_mph = df["trip_distance"] / (df["duration_s"] / 3600)
    rules = {
        "duration_in_range": df["duration_s"].between(MIN_DURATION_S, MAX_DURATION_S),
        "distance_in_range": df["trip_distance"].gt(0) & df["trip_distance"].le(MAX_DISTANCE_MI),
        "pickup_in_month": (pickup.dt.year == year) & (pickup.dt.month == month),
        "known_zones": ~df["PULocationID"].isin(UNKNOWN_ZONES)
        & ~df["DOLocationID"].isin(UNKNOWN_ZONES),
        "speed_plausible": speed_mph.between(MIN_SPEED_MPH, MAX_SPEED_MPH),
    }
    keep = pd.concat(rules, axis=1).all(axis=1)
    report = {name: int((~mask).sum()) for name, mask in rules.items()}
    report["rows_in"] = len(df)
    report["rows_kept"] = int(keep.sum())
    return df[keep].reset_index(drop=True), report

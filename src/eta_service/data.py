"""Load the cleaned TLC data and split it by time."""

from pathlib import Path

import pandas as pd

from eta_service.cleaning import clean_trips
from eta_service.validation import check_drop_rate, validate_raw

SPLIT_MONTHS = {"train": 1, "val": 2, "test": 3}  # months of the chosen year


def load_clean_month(raw_dir, year: int, month: int, validation: dict | None = None):
    path = Path(raw_dir) / f"yellow_tripdata_{year}-{month:02d}.parquet"
    raw = pd.read_parquet(path)
    if validation:
        validate_raw(raw, validation["min_rows"])
    clean, report = clean_trips(raw, year, month)
    if validation:
        check_drop_rate(report, validation["max_drop_fraction"])
    return clean, report


def load_splits(raw_dir, year: int = 2024, months: dict = SPLIT_MONTHS, validation=None):
    """Return ({split: cleaned df}, {split: cleaning report}). Time-based, never random."""
    splits, reports = {}, {}
    for name, month in months.items():
        splits[name], reports[name] = load_clean_month(raw_dir, year, month, validation)
    return splits, reports

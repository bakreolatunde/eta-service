"""Load the cleaned TLC data and split it by time."""

from pathlib import Path

import pandas as pd

from eta_service.cleaning import clean_trips

SPLIT_MONTHS = {"train": 1, "val": 2, "test": 3}  # months of the chosen year


def load_clean_month(raw_dir, year: int, month: int):
    path = Path(raw_dir) / f"yellow_tripdata_{year}-{month:02d}.parquet"
    return clean_trips(pd.read_parquet(path), year, month)


def load_splits(raw_dir, year: int = 2024, months: dict = SPLIT_MONTHS):
    """Return ({split: cleaned df}, {split: cleaning report}). Time-based, never random."""
    splits, reports = {}, {}
    for name, month in months.items():
        splits[name], reports[name] = load_clean_month(raw_dir, year, month)
    return splits, reports

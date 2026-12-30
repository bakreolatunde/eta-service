"""Typical duration of each (pickup zone, dropoff zone) route, learned from past trips."""

import numpy as np
import pandas as pd

KEYS = ["PULocationID", "DOLocationID"]


def fit_route_table(df: pd.DataFrame) -> pd.Series:
    return df.groupby(KEYS)["duration_s"].median()


def route_median(df: pd.DataFrame, table: pd.Series) -> pd.Series:
    """Look up each trip's route. Routes not in the table get NaN."""
    keys = pd.MultiIndex.from_frame(df[KEYS])
    return pd.Series(table.reindex(keys).to_numpy(), index=df.index)


def out_of_fold_route_median(df: pd.DataFrame, n_folds: int = 5) -> pd.Series:
    """For training rows: build each row's value without using that row's own day."""
    fold = df["tpep_pickup_datetime"].dt.day % n_folds
    result = pd.Series(np.nan, index=df.index)
    for k in range(n_folds):
        held_out = fold == k
        result[held_out] = route_median(df[held_out], fit_route_table(df[~held_out]))
    return result

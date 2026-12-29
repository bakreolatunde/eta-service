"""Simple baselines every model has to beat."""

import pandas as pd


def mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float((y_true - y_pred).abs().mean())


def fit_global_median(train: pd.DataFrame) -> float:
    return float(train["duration_s"].median())


def fit_zone_hour_median(train: pd.DataFrame):
    """Median duration per (pickup zone, pickup hour), plus a global fallback."""
    hour = train["tpep_pickup_datetime"].dt.hour.rename("hour")
    table = train.groupby(["PULocationID", hour])["duration_s"].median()
    return table, fit_global_median(train)


def predict_zone_hour_median(df: pd.DataFrame, table: pd.Series, fallback: float) -> pd.Series:
    hour = df["tpep_pickup_datetime"].dt.hour
    keys = pd.MultiIndex.from_arrays([df["PULocationID"], hour])
    preds = pd.Series(table.reindex(keys).to_numpy(), index=df.index)
    return preds.fillna(fallback)

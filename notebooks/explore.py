from pathlib import Path

import pandas as pd

from eta_service.cleaning import clean_trips

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_parquet(ROOT / "data/raw/yellow_tripdata_2024-01.parquet")

clean, report = clean_trips(df, 2024, 1)
print(report)
print(clean["duration_s"].describe())

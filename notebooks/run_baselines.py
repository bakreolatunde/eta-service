from pathlib import Path

from eta_service.baselines import (
    fit_global_median,
    fit_zone_hour_median,
    mae,
    predict_zone_hour_median,
)
from eta_service.data import load_splits

ROOT = Path(__file__).resolve().parents[1]
splits, reports = load_splits(ROOT / "data/raw")
train, val = splits["train"], splits["val"]

for name, r in reports.items():
    print(name, "rows kept:", r["rows_kept"], "of", r["rows_in"])

print("global median MAE (s):", mae(val["duration_s"], fit_global_median(train)))

table, fallback = fit_zone_hour_median(train)
preds = predict_zone_hour_median(val, table, fallback)
print("zone-hour median MAE (s):", mae(val["duration_s"], preds))
print("zone-hour P90 abs error (s):", (val["duration_s"] - preds).abs().quantile(0.9))

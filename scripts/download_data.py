from pathlib import Path
from urllib.request import urlretrieve

BASE = "https://d37ci6vzurychx.cloudfront.net/trip-data"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

for month in (1, 2, 3):
    name = f"yellow_tripdata_2024-{month:02d}.parquet"
    dest = OUT / name
    if not dest.exists():
        print("downloading", name)
        urlretrieve(f"{BASE}/{name}", dest)
print("done")

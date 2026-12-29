"""Build reference/zone_centroids.csv: one (lat, lon) centroid per TLC taxi zone.

Run once from the project root:  python scripts/build_zone_centroids.py
Needs geopandas:  pip install -e ".[geo]"
"""

import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import geopandas as gpd
import pandas as pd

BASE = "https://d37ci6vzurychx.cloudfront.net/misc"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "reference" / "zone_centroids.csv"


def build_centroids(shp_path, lookup_path) -> pd.DataFrame:
    zones = gpd.read_file(shp_path)
    zones = zones.dissolve(by="LocationID")  # a few zones are made of several polygons
    # Centroids are computed in the shapefile's projected CRS, then converted to lat/lon.
    points = zones.geometry.centroid.to_crs(epsg=4326)
    centroids = pd.DataFrame(
        {"LocationID": zones.index, "lat": points.y.to_numpy(), "lon": points.x.to_numpy()}
    )
    lookup = pd.read_csv(lookup_path)[["LocationID", "Borough", "Zone"]]
    # Right join keeps every zone in the lookup, even ones with no geometry.
    return centroids.merge(lookup, on="LocationID", how="right").sort_values("LocationID")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(exist_ok=True)
    zip_path, lookup_path = RAW / "taxi_zones.zip", RAW / "taxi_zone_lookup.csv"
    if not zip_path.exists():
        urlretrieve(f"{BASE}/taxi_zones.zip", zip_path)
    if not lookup_path.exists():
        urlretrieve(f"{BASE}/taxi_zone_lookup.csv", lookup_path)
    shp_dir = RAW / "taxi_zones"
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(shp_dir)
    out = build_centroids(next(shp_dir.rglob("*.shp")), lookup_path)
    out.to_csv(OUT, index=False)
    print("zones in lookup:", len(out), "| with coordinates:", int(out["lat"].notna().sum()))
    print("zones WITHOUT coordinates:")
    print(out[out["lat"].isna()].to_string(index=False))
    print(out.head())


if __name__ == "__main__":
    main()

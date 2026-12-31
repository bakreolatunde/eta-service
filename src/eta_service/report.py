"""Show where the champion model fails on the validation month.

Run from the project root:  python -m eta_service.report
"""

import matplotlib

matplotlib.use("Agg")  # save charts to files without opening a window

import matplotlib.pyplot as plt
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd

from eta_service.config import ROOT, load_config
from eta_service.data import load_clean_month
from eta_service.features import build_features
from eta_service.zones import load_zone_centroids

OUT = ROOT / "reports"


def breakdown(results: pd.DataFrame, by: str) -> pd.DataFrame:
    """Error per group. bias < 0 means the model predicts too short on average."""
    groups = results.groupby(by, observed=True)
    return pd.DataFrame(
        {
            "trips": groups.size(),
            "median_actual_s": groups["actual"].median(),
            "mae_s": groups["abs_error"].mean(),
            "p90_abs_error_s": groups["abs_error"].quantile(0.9),
            "bias_s": groups["error"].mean(),
        }
    ).round(0)


def to_markdown(table: pd.DataFrame) -> str:
    header = [table.index.name, *table.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for label, row in table.iterrows():
        lines.append("| " + " | ".join([str(label)] + [f"{v:,.0f}" for v in row]) + " |")
    return "\n".join(lines)


def main():
    config = load_config()
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / config['mlflow']['tracking_db']).as_posix()}")
    model = mlflow.lightgbm.load_model(f"models:/{config['mlflow']['model_name']}@champion")

    val, _ = load_clean_month(
        ROOT / config["data"]["raw_dir"], config["data"]["year"], config["split"]["val"]
    )
    centroids = load_zone_centroids()
    features = build_features(val, centroids)

    results = pd.DataFrame({"actual": val["duration_s"]})
    results["error"] = model.predict(features) - results["actual"]
    results["abs_error"] = results["error"].abs()
    results["hour"] = features["hour"]
    results["distance"] = pd.cut(
        features["zone_dist_km"],
        bins=[-np.inf, 0, 2, 5, 10, np.inf],
        labels=["same zone", "0-2 km", "2-5 km", "5-10 km", "10+ km"],
    )
    boroughs = centroids.set_index("LocationID")["Borough"]
    results["pickup_borough"] = val["PULocationID"].map(boroughs)

    OUT.mkdir(exist_ok=True)
    sections = ["# Evaluation report (validation month)"]
    for column in ["distance", "pickup_borough", "hour"]:
        table = breakdown(results, column)
        sections += [f"## By {column.replace('_', ' ')}", to_markdown(table)]

    by_hour = breakdown(results, "hour")
    ax = by_hour["mae_s"].plot.bar(figsize=(9, 4), title="MAE by pickup hour")
    ax.set_ylabel("seconds")
    plt.tight_layout()
    plt.savefig(OUT / "mae_by_hour.png", dpi=150)
    sections.append("![MAE by pickup hour](mae_by_hour.png)")

    (OUT / "evaluation.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print(to_markdown(breakdown(results, "distance")))
    print(to_markdown(breakdown(results, "pickup_borough")))
    print(f"full report written to {OUT / 'evaluation.md'}")


if __name__ == "__main__":
    main()

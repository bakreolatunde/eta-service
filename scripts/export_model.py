"""Copy the champion model out of MLflow into model/, ready to be served.

Run from the project root:  python scripts/export_model.py
"""

import json

import mlflow
import mlflow.lightgbm
from mlflow import MlflowClient

from eta_service.config import ROOT, load_config


def main():
    config = load_config()
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / config['mlflow']['tracking_db']).as_posix()}")
    name = config["mlflow"]["model_name"]
    client = MlflowClient()
    champion = client.get_model_version_by_alias(name, "champion")
    booster = mlflow.lightgbm.load_model(f"models:/{name}@champion")

    out = ROOT / "model"
    out.mkdir(exist_ok=True)
    booster.save_model(str(out / "model.txt"))
    metadata = {
        "name": name,
        "version": str(champion.version),
        "val_mae": client.get_run(champion.run_id).data.metrics["val_mae"],
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("exported", metadata)


if __name__ == "__main__":
    main()

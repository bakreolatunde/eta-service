"""Train LightGBM from a config file and log it next to the baselines in MLflow.

Run from the project root:  python -m eta_service.train
"""

import argparse

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
from mlflow import MlflowClient

from eta_service.baselines import (
    fit_global_median,
    fit_zone_hour_median,
    predict_zone_hour_median,
)
from eta_service.config import DEFAULT_CONFIG, ROOT, load_config
from eta_service.data import load_splits
from eta_service.features import FEATURE_COLUMNS, build_features
from eta_service.registry import promote_if_better
from eta_service.zones import load_zone_centroids

PARAMS = load_config()["model"]  # also used by experiment_route.py


def evaluate(y_true, y_pred) -> dict:
    error = (y_true - y_pred).abs()
    return {"val_mae": float(error.mean()), "val_p90_abs_error": float(error.quantile(0.9))}


def log_run(name, metrics):
    mlflow.log_metrics(metrics)
    print(name, {k: round(v, 1) for k, v in metrics.items()})


def main(config_path=DEFAULT_CONFIG):
    config = load_config(config_path)
    tracking_db = ROOT / config["mlflow"]["tracking_db"]
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.as_posix()}")
    mlflow.set_experiment(config["mlflow"]["experiment"])

    splits, _ = load_splits(
        ROOT / config["data"]["raw_dir"],
        config["data"]["year"],
        config["split"],
        config["validation"],
    )
    train, val = splits["train"], splits["val"]
    y_train, y_val = train["duration_s"], val["duration_s"]

    with mlflow.start_run(run_name="baseline-global-median"):
        log_run("global median", evaluate(y_val, fit_global_median(train)))

    with mlflow.start_run(run_name="baseline-zone-hour-median"):
        table, fallback = fit_zone_hour_median(train)
        preds = predict_zone_hour_median(val, table, fallback)
        log_run("zone-hour median", evaluate(y_val, preds))

    centroids = load_zone_centroids()
    X_train, X_val = build_features(train, centroids), build_features(val, centroids)

    with mlflow.start_run(run_name=config["mlflow"]["run_name"]):
        model = lgb.LGBMRegressor(**config["model"])
        stop = lgb.early_stopping(config["training"]["early_stopping_rounds"])
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="mae",
            callbacks=[stop, lgb.log_evaluation(50)],
        )
        mlflow.log_params(config["model"])
        mlflow.log_param("features", ",".join(FEATURE_COLUMNS))
        mlflow.log_param("best_iteration", model.best_iteration_)
        mlflow.log_dict(config, "train_config.json")
        metrics = evaluate(y_val, model.predict(X_val))
        log_run("lightgbm", metrics)
        gain = model.booster_.feature_importance(importance_type="gain")
        mlflow.log_dict(dict(zip(FEATURE_COLUMNS, gain.tolist())), "feature_importance.json")
        name = config["mlflow"]["model_name"]
        info = mlflow.lightgbm.log_model(model.booster_, name="model", registered_model_name=name)
        version = info.registered_model_version
        promoted = promote_if_better(MlflowClient(), name, version, metrics["val_mae"])
        print(f"registered {name} v{version}; new champion: {promoted}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    main(parser.parse_args().config)

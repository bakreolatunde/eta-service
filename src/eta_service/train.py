"""Train LightGBM and log it next to the baselines in MLflow.

Run from the project root:  python -m eta_service.train
"""

from pathlib import Path

import lightgbm as lgb
import mlflow
import mlflow.lightgbm

from eta_service.baselines import (
    fit_global_median,
    fit_zone_hour_median,
    predict_zone_hour_median,
)
from eta_service.data import load_splits
from eta_service.features import FEATURE_COLUMNS, build_features
from eta_service.zones import load_zone_centroids

ROOT = Path(__file__).resolve().parents[2]
PARAMS = {
    "objective": "mae",  # train on the same error we report
    "n_estimators": 500,
    "learning_rate": 0.1,
    "num_leaves": 127,
    "min_child_samples": 100,
    "random_state": 42,
}


def evaluate(y_true, y_pred) -> dict:
    error = (y_true - y_pred).abs()
    return {"val_mae": float(error.mean()), "val_p90_abs_error": float(error.quantile(0.9))}


def log_run(name, metrics):
    mlflow.log_metrics(metrics)
    print(name, {k: round(v, 1) for k, v in metrics.items()})


def main():
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("eta-prediction")

    splits, _ = load_splits(ROOT / "data" / "raw")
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

    with mlflow.start_run(run_name="lightgbm-v1"):
        model = lgb.LGBMRegressor(**PARAMS)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="mae",
            callbacks=[lgb.early_stopping(30), lgb.log_evaluation(50)],
        )
        mlflow.log_params(PARAMS)
        mlflow.log_param("features", ",".join(FEATURE_COLUMNS))
        mlflow.log_param("best_iteration", model.best_iteration_)
        log_run("lightgbm", evaluate(y_val, model.predict(X_val)))
        gain = model.booster_.feature_importance(importance_type="gain")
        mlflow.log_dict(dict(zip(FEATURE_COLUMNS, gain.tolist())), "feature_importance.json")
        mlflow.lightgbm.log_model(model.booster_, name="model")


if __name__ == "__main__":
    main()

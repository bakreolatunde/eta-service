"""Experiment: add each route's typical January duration as a feature.

Run from the project root:  python -m eta_service.experiment_route
"""

import lightgbm as lgb
import mlflow

from eta_service.data import load_splits
from eta_service.features import build_features
from eta_service.route_history import fit_route_table, out_of_fold_route_median, route_median
from eta_service.train import PARAMS, ROOT, evaluate, log_run
from eta_service.zones import load_zone_centroids


def main():
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("eta-prediction")

    splits, _ = load_splits(ROOT / "data" / "raw")
    train, val = splits["train"], splits["val"]
    centroids = load_zone_centroids()
    X_train, X_val = build_features(train, centroids), build_features(val, centroids)

    X_train["route_median_s"] = out_of_fold_route_median(train)
    X_val["route_median_s"] = route_median(val, fit_route_table(train))  # January only

    with mlflow.start_run(run_name="lightgbm-v2-route-median"):
        model = lgb.LGBMRegressor(**PARAMS)
        model.fit(
            X_train,
            train["duration_s"],
            eval_set=[(X_val, val["duration_s"])],
            eval_metric="mae",
            callbacks=[lgb.early_stopping(30), lgb.log_evaluation(50)],
        )
        mlflow.log_params(PARAMS)
        mlflow.log_param("features", ",".join(X_train.columns))
        mlflow.log_param("best_iteration", model.best_iteration_)
        log_run("lightgbm-v2", evaluate(val["duration_s"], model.predict(X_val)))
        gain = model.booster_.feature_importance(importance_type="gain")
        mlflow.log_dict(dict(zip(X_train.columns, gain.tolist())), "feature_importance.json")


if __name__ == "__main__":
    main()

"""Promote a registered model to 'champion' only if it beats the current one."""

from mlflow.exceptions import MlflowException

ALIAS = "champion"


def promote_if_better(client, model_name: str, version, val_mae: float) -> bool:
    try:
        champion = client.get_model_version_by_alias(model_name, ALIAS)
    except MlflowException:  # no champion yet
        champion = None
    if champion:
        best_mae = client.get_run(champion.run_id).data.metrics["val_mae"]
        if val_mae >= best_mae:
            return False
    client.set_registered_model_alias(model_name, ALIAS, version)
    return True

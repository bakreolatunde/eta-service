from types import SimpleNamespace

from mlflow.exceptions import MlflowException

from eta_service.registry import promote_if_better


class FakeClient:
    def __init__(self):
        self.champion = None
        self.maes = {"run1": 200.0}

    def get_model_version_by_alias(self, name, alias):
        if self.champion is None:
            raise MlflowException("no alias")
        return SimpleNamespace(run_id=f"run{self.champion}")

    def get_run(self, run_id):
        return SimpleNamespace(data=SimpleNamespace(metrics={"val_mae": self.maes[run_id]}))

    def set_registered_model_alias(self, name, alias, version):
        self.champion = version


def test_only_a_better_model_is_promoted():
    client = FakeClient()
    assert promote_if_better(client, "m", 1, 200.0)  # first model
    assert not promote_if_better(client, "m", 2, 205.0)  # worse
    assert client.champion == 1
    assert promote_if_better(client, "m", 3, 190.0)  # better
    assert client.champion == 3

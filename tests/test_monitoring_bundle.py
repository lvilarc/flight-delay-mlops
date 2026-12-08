"""bundle.py: the monitoring files of a version, fetched from a throwaway MLflow store."""

import json

import pandas as pd
import pytest

mlflow = pytest.importorskip("mlflow")  # only installed with the train group

from sklearn.linear_model import LogisticRegression

from src.monitoring import bundle
from src.training import tracking


@pytest.fixture
def version(tmp_path, monkeypatch):
    """A registered version whose run has both monitoring files, promoted to champion.

    Registering moves no alias (D-006): the fixture points champion at it, as Promote would, since
    the bundle is fetched for the model the API serves.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "ontime_2022_01.csv").write_text("FL_DATE\n1/1/2022 12:00:00 AM\n")
    X = pd.DataFrame({"DISTANCE": [100.0, 200.0, 300.0]})
    model = LogisticRegression().fit(X, ["on_time", "moderate_delay", "severe_delay"])
    with tracking.start_run("logreg", raw):
        number = str(tracking.log_model(model, X.head(2)))
    for name in bundle.FILES:
        tracking.log_version_dict(number, {"model_version": number}, name)
    mlflow.MlflowClient().set_registered_model_alias(tracking.REGISTERED_MODEL, tracking.CHAMPION_ALIAS, number)
    return number


def test_bundle_writes_both_files_and_the_version(version, tmp_path):
    """The champion's two monitoring files land in the folder, with a model_version file."""
    out = bundle.main(["--alias", tracking.CHAMPION_ALIAS, "--out", str(tmp_path / "champion")])
    assert sorted(p.name for p in out.iterdir()) == sorted([*bundle.FILES, "model_version"])
    assert (out / "model_version").read_text() == f"{version}\n"


def test_files_of_another_version_are_refused(tmp_path):
    """Files made for another model version are never shipped with this one."""
    for name in bundle.FILES:
        (tmp_path / name).write_text(json.dumps({"model_version": "8"}))
    with pytest.raises(ValueError, match="expected 9"):
        bundle.check_versions(tmp_path, "9")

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
    """A registered version whose run has both monitoring files."""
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
    return number


def test_bundle_writes_both_files_and_the_version(version, tmp_path):
    out = bundle.main(["--alias", tracking.CHALLENGER_ALIAS, "--out", str(tmp_path / "champion")])
    assert sorted(p.name for p in out.iterdir()) == sorted([*bundle.FILES, "model_version"])
    assert (out / "model_version").read_text() == f"{version}\n"


def test_files_of_another_version_are_refused(tmp_path):
    for name in bundle.FILES:
        (tmp_path / name).write_text(json.dumps({"model_version": "8"}))
    with pytest.raises(ValueError, match="expected 9"):
        bundle.check_versions(tmp_path, "9")

"""tracking.py against a throwaway local MLflow store (no server needed)."""

import copy
from pathlib import Path

import pandas as pd
import pytest
import yaml

mlflow = pytest.importorskip("mlflow")  # only installed with the train group

from sklearn.linear_model import LogisticRegression

from src.training import tracking

TRAIN_YAML = Path(__file__).parents[1] / "configs" / "train.yaml"


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A throwaway MLflow store in tmp_path, and a raw folder with one tiny CSV (for data_version)."""
    monkeypatch.chdir(tmp_path)  # a sqlite store puts artifacts in ./mlruns
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "ontime_2022_01.csv").write_text("FL_DATE\n1/1/2022 12:00:00 AM\n")
    return raw


@pytest.fixture
def model_and_data():
    """A tiny fitted model with all three classes, and its input data."""
    X = pd.DataFrame({"DISTANCE": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0]})
    y = ["on_time", "on_time", "moderate_delay", "moderate_delay", "severe_delay", "severe_delay"]
    return LogisticRegression().fit(X, y), X


def all_metrics(value=0.5):
    """Every D-006 metric, all set to the same value."""
    return {name: value for name in tracking.REQUIRED_METRICS}


def test_requires_tracking_uri(monkeypatch, tmp_path):
    """Without MLFLOW_TRACKING_URI the run refuses to start, instead of silently writing to ./mlruns."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with pytest.raises(RuntimeError, match="MLFLOW_TRACKING_URI"), tracking.start_run("lgbm", tmp_path):
        pass


def test_full_run_follows_d006(store, model_and_data):
    """A full run logs the D-006 params, metrics, tags and artifacts, and registers a loadable challenger."""
    model, X = model_and_data
    with tracking.start_run("logreg", store) as run:
        tracking.log_params("logreg", {"C": 1.0}, 42, ["DISTANCE"], "calendar", 1,
                            ("2022-01-01", "2022-12-31"), ("2023-01-01", "2023-06-30"),
                            ("2023-07-01", "2023-12-31"))
        tracking.log_decision({"rule": "min_cost", "cost": [[0, 1, 2], [3, 0, 1], [4, 1, 0]]})
        tracking.log_metrics(all_metrics())
        tracking.log_confusion_matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        version = tracking.log_model(model, X.head(2))

    client = mlflow.MlflowClient()
    logged = client.get_run(run.info.run_id)
    assert logged.info.run_name.startswith("logreg-")
    assert logged.data.params["model"] == "logreg"
    assert logged.data.params["C"] == "1.0"
    assert logged.data.params["seed"] == "42"
    assert logged.data.params["split_strategy"] == "calendar"
    assert logged.data.params["val_end"] == "2023-06-30"
    assert logged.data.params["n_folds"] == "1"
    assert logged.data.params["test_start"] == "2023-07-01"
    assert logged.data.params["decision_rule"] == "min_cost"
    assert logged.data.params["decision_cost"] == "[[0, 1, 2], [3, 0, 1], [4, 1, 0]]"
    assert set(tracking.REQUIRED_METRICS) <= set(logged.data.metrics)
    for tag in ("git_commit", "git_branch", "git_dirty", "author", "data_version"):
        assert tag in logged.data.tags
    assert logged.data.tags["data_version"].startswith("1files-")

    artifacts = {a.path for a in client.list_artifacts(run.info.run_id)}
    assert "confusion_matrix.csv" in artifacts

    alias = client.get_model_version_by_alias(tracking.REGISTERED_MODEL, tracking.CHALLENGER_ALIAS)
    assert alias.version == version
    loaded = mlflow.pyfunc.load_model(f"models:/{tracking.REGISTERED_MODEL}@{tracking.CHALLENGER_ALIAS}")
    assert list(loaded.predict(X)) == list(model.predict(X))


def test_fold_run_is_nested_with_the_parent_tags(store):
    """A fold run sits under the parent, is named fold-<n>, logs its dates and keeps the D-006 tags."""
    with (tracking.start_run("lgbm", store) as parent,
          tracking.start_fold_run(2, ("2022-01-01", "2022-06-04"), ("2022-06-05", "2022-11-06")) as fold):
        tracking.log_metrics(all_metrics())

    logged = mlflow.MlflowClient().get_run(fold.info.run_id)
    assert logged.info.run_name == "fold-2"
    assert logged.data.tags["mlflow.parentRunId"] == parent.info.run_id
    assert logged.data.params["fold"] == "2"
    assert logged.data.params["val_end"] == "2022-11-06"
    for tag in ("git_commit", "git_branch", "git_dirty", "author", "data_version"):
        assert tag in logged.data.tags


def test_fold_run_needs_a_parent():
    """A fold outside a training run would be a loose run, so it is refused."""
    with pytest.raises(RuntimeError, match="inside start_run"), \
            tracking.start_fold_run(1, ("2022-01-01", "2022-01-31"), ("2022-02-01", "2022-02-28")):
        pass


def test_log_config_saves_the_config_after_overrides(store):
    """The run keeps the in-memory config (with overrides), not the file on disk."""
    on_disk = yaml.safe_load(TRAIN_YAML.read_text())
    used = copy.deepcopy(on_disk)
    used["models"]["lgbm"]["num_leaves"] = on_disk["models"]["lgbm"]["num_leaves"] + 1  # an override

    with tracking.start_run("lgbm", store) as run:
        tracking.log_config(used)

    saved = yaml.safe_load(mlflow.artifacts.load_text(f"{run.info.artifact_uri}/train.yaml"))
    assert saved == used
    assert saved != on_disk


def test_missing_metric_is_rejected(store):
    """A run missing a D-006 metric fails and names it, so every run stays comparable."""
    metrics = all_metrics()
    del metrics["recall_severe_delay"]
    with tracking.start_run("lgbm", store), pytest.raises(ValueError, match="recall_severe_delay"):
        tracking.log_metrics(metrics)


def test_data_version_changes_with_files(tmp_path):
    """Adding a raw file changes data_version."""
    (tmp_path / "ontime_2022_01.csv").write_text("a")
    first = tracking.data_version(tmp_path)
    (tmp_path / "ontime_2022_02.csv").write_text("b")
    assert tracking.data_version(tmp_path) != first


def test_data_version_prefers_the_dvc_hash(tmp_path, monkeypatch):
    """DATA_VERSION, set by train.yml from data/raw.dvc, wins over the names and sizes hash."""
    (tmp_path / "ontime_2022_01.csv").write_text("a")
    monkeypatch.setenv("DATA_VERSION", "dvc-54c20b8ef9fae94f963f917fde00004e")
    assert tracking.data_version(tmp_path) == "dvc-54c20b8ef9fae94f963f917fde00004e"


@pytest.fixture
def no_git(monkeypatch):
    """No git and no lineage env vars, as in a training image built without the build args."""
    monkeypatch.setattr(tracking, "_git", lambda *args: None)
    for var in ("GIT_COMMIT", "GIT_BRANCH", "GIT_DIRTY", "GITHUB_HEAD_REF", "GITHUB_REF_NAME", "GITHUB_ACTIONS"):
        monkeypatch.delenv(var, raising=False)


def test_baked_lineage_wins_over_git(monkeypatch):
    """The GIT_* values baked into the training image are used before asking git."""
    monkeypatch.setattr(tracking, "_git", lambda *args: "from-git")
    monkeypatch.setenv("GIT_COMMIT", "abc123")
    monkeypatch.setenv("GIT_BRANCH", "main")
    monkeypatch.setenv("GIT_DIRTY", "false")
    assert tracking._git_commit() == "abc123"
    assert tracking._git_branch() == "main"
    assert tracking._git_dirty() == "false"


def test_lineage_without_git_is_unknown(no_git):
    """Without git or the baked values the tags say unknown; git_dirty never claims clean code."""
    assert tracking._git_commit() == "unknown"
    assert tracking._git_branch() == "unknown"
    assert tracking._git_dirty() == "unknown"


def test_git_dirty_from_git(monkeypatch):
    """With git, git_dirty is true when there are uncommitted changes and false when there are none."""
    monkeypatch.delenv("GIT_DIRTY", raising=False)
    monkeypatch.setattr(tracking, "_git", lambda *args: " M src/training/train.py")
    assert tracking._git_dirty() == "true"
    monkeypatch.setattr(tracking, "_git", lambda *args: "")
    assert tracking._git_dirty() == "false"


def test_ci_refuses_unknown_commit(store, no_git, monkeypatch):
    """In CI a run with an unknown commit refuses to start, so no untraceable model gets registered."""
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    with pytest.raises(RuntimeError, match="git_commit is unknown"), tracking.start_run("lgbm", store):
        pass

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
    """A full run logs the D-006 params, metrics, tags and artifacts, and registers a loadable version."""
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
    for tag in ("git_commit", "git_branch", "author", "data_version"):
        assert tag in logged.data.tags
    assert logged.data.tags["data_version"].startswith("1files-")

    artifacts = {a.path for a in client.list_artifacts(run.info.run_id)}
    assert "confusion_matrix.csv" in artifacts

    assert not client.get_model_version(tracking.REGISTERED_MODEL, str(version)).aliases  # registering is not choosing
    loaded = mlflow.pyfunc.load_model(f"models:/{tracking.REGISTERED_MODEL}/{version}")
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
    for tag in ("git_commit", "git_branch", "author", "data_version"):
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
    for var in ("GIT_COMMIT", "GIT_BRANCH", "GITHUB_HEAD_REF", "GITHUB_REF_NAME", "GITHUB_ACTIONS"):
        monkeypatch.delenv(var, raising=False)


def test_baked_lineage_wins_over_git(monkeypatch):
    """The GIT_* values baked into the training image are used before asking git."""
    monkeypatch.setattr(tracking, "_git", lambda *args: "from-git")
    monkeypatch.setenv("GIT_COMMIT", "abc123")
    monkeypatch.setenv("GIT_BRANCH", "main")
    assert tracking._git_commit() == "abc123"
    assert tracking._git_branch() == "main"


def test_lineage_without_git_is_unknown(no_git):
    """Without git or the baked values the tags say unknown."""
    assert tracking._git_commit() == "unknown"
    assert tracking._git_branch() == "unknown"


def test_ci_refuses_unknown_commit(store, no_git, monkeypatch):
    """In CI a run with an unknown commit refuses to start, so no untraceable model gets registered."""
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    with pytest.raises(RuntimeError, match="git_commit is unknown"), tracking.start_run("lgbm", store):
        pass


def register_version(store, model, X):
    """A training run as train.py logs it (test period, train.yaml), registered with no alias."""
    with tracking.start_run("logreg", store) as run:
        tracking.log_params("logreg", {"C": 1.0}, 42, ["DISTANCE"], "expanding", 3,
                            ("2022-01-01", "2023-09-12"), ("2022-06-01", "2023-09-12"),
                            ("2023-09-13", "2023-12-31"))
        tracking.log_config({"features": ["DISTANCE"], "decision": {"rule": "argmax"}})
        tracking.log_metrics(all_metrics())
        version = tracking.log_model(model, X.head(2))
    return str(version), run.info.run_id


def test_a_registered_version_gives_back_its_run_config_and_model(store, model_and_data):
    """holdout.py finds the run of a version, its test period and train.yaml, and a model with predict_proba."""
    model, X = model_and_data
    version, run_id = register_version(store, model, X)

    tracking.set_challenger(version)
    assert tracking.resolve_version(alias=tracking.CHALLENGER_ALIAS) == version
    assert tracking.resolve_version(version=version) == version
    assert tracking.version_run(version) == run_id
    params = tracking.run_params(run_id)
    assert (params["test_start"], params["test_end"]) == ("2023-09-13", "2023-12-31")
    assert tracking.run_config(run_id)["features"] == ["DISTANCE"]
    loaded = tracking.load_version(version)
    assert loaded.predict_proba(X).shape == (len(X), 3)


def test_resolve_version_needs_exactly_one_of_version_and_alias(store):
    """A version is named by a number or by an alias, never both or neither."""
    with pytest.raises(ValueError, match="exactly one"):
        tracking.resolve_version()
    with pytest.raises(ValueError, match="exactly one"):
        tracking.resolve_version("1", "champion")


def test_test_evaluation_goes_into_the_version_run_and_tags(store, model_and_data):
    """The test metrics sit next to the fold metrics (test_ prefix), with the report and the tags."""
    model, X = model_and_data
    version, run_id = register_version(store, model, X)
    report = {"metrics": all_metrics(0.3), "confusion": [[5, 1, 0], [1, 2, 0], [0, 1, 1]], "flights": 11}

    tracking.log_test_evaluation(version, report)

    client = mlflow.MlflowClient()
    logged = client.get_run(run_id)
    assert logged.data.metrics["test_macro_f1"] == 0.3
    assert logged.data.metrics["macro_f1"] == 0.5             # the fold metric is untouched
    artifacts = {a.path for a in client.list_artifacts(run_id)}
    assert {tracking.TEST_REPORT, "test_confusion_matrix.csv"} <= artifacts
    assert mlflow.artifacts.load_dict(f"runs:/{run_id}/{tracking.TEST_REPORT}")["flights"] == 11
    tags = client.get_model_version(tracking.REGISTERED_MODEL, version).tags
    assert tags["test_macro_f1"] == "0.3000"
    assert tags["test_expected_cost"] == "0.3000"


def test_test_evaluation_missing_a_metric_is_rejected(store, model_and_data):
    """A report missing a D-006 metric is refused, so every tested version stays comparable."""
    model, X = model_and_data
    version, _ = register_version(store, model, X)
    metrics = all_metrics()
    del metrics["expected_cost"]
    with pytest.raises(ValueError, match="expected_cost"):
        tracking.log_test_evaluation(version, {"metrics": metrics, "confusion": [[1, 0, 0]] * 3})


def test_a_document_logged_on_a_version_can_be_downloaded_back(store, model_and_data, tmp_path):
    """The drift reference goes into the version's run and comes back as a file."""
    model, X = model_and_data
    version, run_id = register_version(store, model, X)
    tracking.log_version_dict(version, {"model_version": version}, tracking.DRIFT_REFERENCE)

    assert tracking.DRIFT_REFERENCE in {a.path for a in mlflow.MlflowClient().list_artifacts(run_id)}
    [path] = tracking.download_version_files(version, [tracking.DRIFT_REFERENCE], tmp_path / "out")
    assert path == tmp_path / "out" / tracking.DRIFT_REFERENCE
    assert path.read_text().strip().startswith("{")


def test_holdout_report_can_be_loaded_for_a_registered_version(store, model_and_data):
    """The recommendation can read Holdout JSON from the version's own training run."""
    model, X = model_and_data
    version, _ = register_version(store, model, X)
    assert tracking.load_test_evaluation(version) is None

    report = {
        "model_version": version,
        "period": {"start": "2023-07-01", "end": "2023-09-30"},
        "evaluation_data_version": "dvc-test",
        "flights": 3,
        "true_shares": {"on_time": 0.67, "moderate_delay": 0.33, "severe_delay": 0.0},
        "metrics": all_metrics(),
        "confusion": [[2, 0, 0], [0, 1, 0], [0, 0, 0]],
    }
    tracking.log_test_evaluation(version, report)

    assert tracking.load_test_evaluation(version) == report


def registered_and_tested(store, model, X, expected_cost=0.3, staged=True):
    """A registered version that went through Holdout (test numbers, challenger) and, by default, staging."""
    version, _ = register_version(store, model, X)
    report = {"metrics": all_metrics(expected_cost), "confusion": [[1, 0, 0]] * 3, "flights": 3}
    tracking.log_test_evaluation(version, report)
    assert tracking.set_challenger(version)
    if staged:
        tracking.mark_staged(version, "flight-api:test")
    return version


def test_testing_the_champion_leaves_the_challenger_alone(store, model_and_data):
    """Holdout on the champion gives it test numbers but does not make it its own challenger."""
    model, X = model_and_data
    champion = registered_and_tested(store, model, X)
    tracking.promote_challenger()
    challenger = registered_and_tested(store, model, X)

    assert tracking.set_challenger(champion) is False
    assert tracking.alias_version(tracking.CHALLENGER_ALIAS) == challenger


def test_promote_moves_champion_to_the_tested_challenger(store, model_and_data):
    """Promote makes the challenger champion and records the version it replaced."""
    model, X = model_and_data
    first = registered_and_tested(store, model, X)
    assert tracking.promote_challenger() == (first, None)
    second = registered_and_tested(store, model, X)

    assert tracking.promote_challenger() == (second, first)
    assert tracking.alias_version(tracking.CHAMPION_ALIAS) == second
    tags = mlflow.MlflowClient().get_model_version(tracking.REGISTERED_MODEL, second).tags
    assert tags["previous_champion"] == first


def test_promote_refuses_without_a_tested_challenger(store, model_and_data):
    """No challenger, a challenger never tested, or one already champion: nothing is promoted."""
    model, X = model_and_data
    with pytest.raises(RuntimeError, match="No challenger"):
        tracking.promote_challenger()

    untested, _ = register_version(store, model, X)
    tracking.set_challenger(untested)
    with pytest.raises(RuntimeError, match="no test numbers"):
        tracking.promote_challenger()

    registered_and_tested(store, model, X)
    tracking.promote_challenger()
    with pytest.raises(RuntimeError, match="already is the champion"):
        tracking.promote_challenger()


def test_rollback_puts_the_previous_champion_back(store, model_and_data):
    """After a failed deploy, champion returns to the version it replaced and the new one is challenger again."""
    model, X = model_and_data
    first = registered_and_tested(store, model, X)
    tracking.promote_challenger()
    with pytest.raises(RuntimeError, match="no previous champion"):
        tracking.rollback_champion()

    second = registered_and_tested(store, model, X)
    tracking.promote_challenger()
    assert tracking.rollback_champion() == (first, second)
    assert tracking.alias_version(tracking.CHAMPION_ALIAS) == first
    assert tracking.alias_version(tracking.CHALLENGER_ALIAS) == second


def test_promote_needs_a_passed_staging_deploy(store, model_and_data):
    """A challenger never deployed to staging, or whose last staging deploy failed, is not promoted."""
    model, X = model_and_data
    version = registered_and_tested(store, model, X, staged=False)
    with pytest.raises(RuntimeError, match="staging deploy"):
        tracking.promote_challenger()

    tracking.mark_staged(version, "flight-api:abc")
    tracking.mark_staged(version, None)
    with pytest.raises(RuntimeError, match="staging deploy"):
        tracking.promote_challenger()

    tracking.mark_staged(version, "flight-api:def")
    assert tracking.promote_challenger() == (version, None)
    tags = mlflow.MlflowClient().get_model_version(tracking.REGISTERED_MODEL, version).tags
    assert tags[tracking.STAGED_TAG] == "flight-api:def"

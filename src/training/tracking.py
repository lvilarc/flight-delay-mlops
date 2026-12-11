"""MLflow logging for training runs, following D-006 in docs/decisions.md.

This is the only training module that imports mlflow, so the naming convention lives in one place.
The server comes from MLFLOW_TRACKING_URI (dev: http://localhost:5000, prod: VM1), never from code.

Usage from train.py:

    name = cfg["model"]
    with tracking.start_run(name, raw_dir):
        tracking.log_params(name, cfg["models"][name], cfg["seed"], cfg["features"],
                            strategy, n_folds, train_period, val_period, test_period)
        tracking.log_decision(cfg["decision"])
        tracking.log_config(cfg)            # the config after overrides, not the file on disk
        for number, fold in enumerate(folds, start=1):  # only with several folds (expanding, blocked)
            with tracking.start_fold_run(number, fold.train, fold.validation):
                tracking.log_metrics(fold_metrics)
                tracking.log_confusion_matrix(fold_matrix)
        tracking.log_metrics(metrics)       # with folds: the mean over them
        tracking.log_confusion_matrix(matrix)
        tracking.log_model(pipeline, example, spec.skops_trusted_types)

Usage from holdout.py (the test period of a registered version, logged into its training run):

    run_id = tracking.version_run(version)
    config, params = tracking.run_config(run_id), tracking.run_params(run_id)
    model = tracking.load_version(version)
    tracking.log_test_evaluation(version, report)
"""

import getpass
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.sklearn import log_model as log_sklearn_model

from src.training.labels import CLASSES
from src.training.paths import PROJECT_ROOT

EXPERIMENT = "flight-delay"
COMPARISON_EXPERIMENT = "flight-delay-holdout"  # one run per Holdout: challenger and champion on the same flights
REGISTERED_MODEL = "flight-delay"
CHALLENGER_ALIAS = "challenger"     # the version chosen and tested (holdout.py --challenger), D-006
CHAMPION_ALIAS = "champion"         # what the API serves; only the challenger can become it (promote.py)
TESTED_TAG = "test_expected_cost"   # set by log_test_evaluation: a version without it was never tested
STAGED_TAG = "staging_deploy"       # set by deploy.yml after the version passed its deploy to VM2 (D-023)
TEST_REPORT = "test_evaluation.json"    # holdout.py's report, an artifact of the version's run
DRIFT_REFERENCE = "drift_reference.json"    # src/monitoring/reference.py's output, same place

REQUIRED_METRICS = [
    "expected_cost",                # D-011
    "log_loss",
    "macro_f1",
    "accuracy",
    *(f"{metric}_{cls}" for metric in ("precision", "recall", "f1") for cls in CLASSES),
]


def _git(*args: str) -> str | None:
    """Run a git command in the project root and return its output, or None if git is missing or fails.

    Running it in the project root, not the current folder, keeps the git tags right wherever
    train.py is started from (a CI runner or a cron job may start elsewhere).
    """
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, check=True, cwd=PROJECT_ROOT)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _git_commit() -> str:
    """Commit of the code being run.

    The training image has no .git, so its build bakes the commit into GIT_COMMIT
    (docker/train.Dockerfile); everywhere else it comes from git.
    """
    return os.getenv("GIT_COMMIT") or _git("rev-parse", "HEAD") or "unknown"


def _git_branch() -> str:
    """Current branch name.

    GIT_BRANCH comes first, baked into the training image like GIT_COMMIT. GitHub Actions checks out
    a detached HEAD, so there the branch comes from its env vars (GITHUB_HEAD_REF on pull requests,
    GITHUB_REF_NAME otherwise).
    """
    return (os.getenv("GIT_BRANCH") or os.getenv("GITHUB_HEAD_REF") or os.getenv("GITHUB_REF_NAME")
            or _git("rev-parse", "--abbrev-ref", "HEAD") or "unknown")


def _author() -> str:
    """Who started the run: the GitHub user in CI, else the git user name, else the OS user."""
    return os.getenv("GITHUB_ACTOR") or _git("config", "user.name") or getpass.getuser()


def data_version(raw_dir: str | Path) -> str:
    """The DVC hash of data/raw when given, else a short hash of the raw file names and sizes.

    train.yml passes DATA_VERSION (dvc-<md5> from data/raw.dvc) once it checked the data on VM1
    matches the commit (D-021). Without it, as on a laptop, the names and sizes hash changes when a
    month is added or re-downloaded.
    """
    if dvc_version := os.getenv("DATA_VERSION"):
        return dvc_version
    files = sorted(Path(raw_dir).glob("ontime_*.csv"))
    digest = hashlib.sha256()
    for f in files:
        digest.update(f"{f.name}:{f.stat().st_size}\n".encode())
    return f"{len(files)}files-{digest.hexdigest()[:12]}"


@contextmanager
def start_run(model_name: str, raw_dir: str | Path) -> Generator[mlflow.ActiveRun, None, None]:
    """Open a run in the flight-delay experiment, named <model>-<YYYYMMDD-HHMM>, with the D-006 tags."""
    if not os.getenv("MLFLOW_TRACKING_URI"):
        # Without it mlflow silently writes to ./mlruns, and the run never reaches the server
        raise RuntimeError("MLFLOW_TRACKING_URI is not set (dev: http://localhost:5000, see .env.example)")

    tags = {
        "git_commit": _git_commit(),
        "git_branch": _git_branch(),
        "author": _author(),
        "data_version": data_version(raw_dir),
    }
    if os.getenv("GITHUB_ACTIONS") == "true" and tags["git_commit"] == "unknown":
        # A model registered from CI must be traceable to the code that trained it
        raise RuntimeError("git_commit is unknown in CI: build the training image with "
                           "--build-arg GIT_COMMIT=... (see docker/train.Dockerfile)")

    mlflow.set_experiment(EXPERIMENT)
    run_name = f"{model_name}-{datetime.now():%Y%m%d-%H%M}"
    with mlflow.start_run(run_name=run_name, tags=tags) as run:
        yield run


@contextmanager
def start_fold_run(
    number: int, train_period: tuple[Any, Any], val_period: tuple[Any, Any]
) -> Generator[mlflow.ActiveRun, None, None]:
    """Open fold-<number> as a run nested under the active run, with its dates and the parent's D-006 tags.

    A fold logs the same metrics and confusion matrix as a single-split run, so one fold can be
    inspected like any run. Its model is not logged: folds only measure the config.
    """
    parent = mlflow.active_run()
    if parent is None:
        raise RuntimeError("start_fold_run must be called inside start_run")
    # Copy the git/author/data tags; mlflow.* are MLflow's own (run name, parent id) and set per run
    tags = {k: v for k, v in MlflowClient().get_run(parent.info.run_id).data.tags.items()
            if not k.startswith("mlflow.")}
    with mlflow.start_run(run_name=f"fold-{number}", nested=True, tags=tags) as run:
        mlflow.log_params({
            "fold": number,
            "train_start": str(train_period[0]), "train_end": str(train_period[1]),
            "val_start": str(val_period[0]), "val_end": str(val_period[1]),
        })
        yield run


def log_params(
    model_name: str,
    model_params: Mapping[str, Any],
    seed: int,
    features: Sequence[str],
    split_strategy: str,
    n_folds: int,
    train_period: tuple[Any, Any],
    val_period: tuple[Any, Any] | None,
    test_period: tuple[Any, Any],
) -> None:
    """The chosen model and only its own hyperparameters, the seed, the features and the split's date ranges.

    train_* is what the registered model was trained on; val_* spans every fold's validation days
    (None for a retraining, which has no folds);
    test_* is held out for promotion. The blocks of models that were not trained are left out; the
    full config is attached by log_config.
    """
    mlflow.log_params({
        "model": model_name,
        **model_params,
        "seed": seed,
        "features": ",".join(features),
        "split_strategy": split_strategy,
        "n_folds": n_folds,
        "train_start": str(train_period[0]), "train_end": str(train_period[1]),
        **({"val_start": str(val_period[0]), "val_end": str(val_period[1])} if val_period else {}),
        "test_start": str(test_period[0]), "test_end": str(test_period[1]),
    })


def log_decision(decision: Mapping[str, Any]) -> None:
    """The decision rule and the cost matrix (D-011), as params decision_rule and decision_cost.

    The matrix is one string, rows in CLASSES order, e.g. [[0, 1, 2], [3, 0, 1], [4, 1, 0]].
    """
    mlflow.log_params({"decision_rule": decision["rule"], "decision_cost": str(decision["cost"])})


def log_config(config: Mapping[str, Any]) -> None:
    """Attach the config the run actually used (configs/train.yaml after overrides) as train.yaml.

    It is saved from memory, not copied from disk: with an override like models.lgbm.num_leaves=31
    the file still says 63, and only the in-memory config matches the model. The saved train.yaml
    can be passed back to train.py to rebuild the same model.
    """
    mlflow.log_dict(dict(config), "train.yaml")


def log_retraining(champion: str, reason: str, live_flights: int, live_weight: float,
                   live_version_file: str | None) -> None:
    """What makes a run a retraining (D-024): the version it repeats, why it started, and its live data.

    The live data is not in git: live.dvc, attached here, is what `dvc pull` needs to get it back.
    """
    mlflow.log_params({"live_flights": live_flights, "live_weight": live_weight})
    mlflow.set_tags({"retrained_from": champion, "retrain_reason": reason})
    if live_version_file:
        mlflow.log_text(Path(live_version_file).read_text(), "live.dvc")


def log_fit_seconds(seconds: float) -> None:
    """How long the fit took, the only metric a retraining has before its test."""
    mlflow.log_metric("final_fit_seconds", seconds)


def log_metrics(metrics: Mapping[str, float]) -> None:
    """Validation metrics. Fails if any D-006 metric is missing, so every run can be compared."""
    missing = [m for m in REQUIRED_METRICS if m not in metrics]
    if missing:
        raise ValueError(f"Missing D-006 metrics: {missing}")
    mlflow.log_metrics({name: float(value) for name, value in metrics.items()})


def log_confusion_matrix(matrix: Sequence[Sequence[int]], labels: Sequence[str] = CLASSES) -> None:
    """Rows are the true class, columns the predicted class."""
    table = pd.DataFrame(matrix, index=[f"true_{c}" for c in labels], columns=[f"pred_{c}" for c in labels])
    mlflow.log_text(table.to_csv(), "confusion_matrix.csv")


def log_model(model: Any, input_example: pd.DataFrame, trusted_types: Sequence[str] = (),
              register: bool = True) -> int | None:
    """Log the fitted sklearn pipeline and register it as a new version, without moving any alias.

    MLflow saves sklearn models with skops, which only loads types on an allowlist (safer than pickle).
    `trusted_types` are the extra types this model needs, from its ModelSpec (models/<name>.py).
    Returns the registered model version. Registering is not choosing: a version becomes challenger
    only when someone tests it (holdout.py --challenger, D-006).

    With register=False (experiments from a branch, D-019) the model is only logged in the run: no
    new version, so it can never be tested or promoted. Returns None then.
    """
    signature = infer_signature(input_example, model.predict(input_example))
    info = log_sklearn_model(
        model,
        name="model",
        signature=signature,
        input_example=input_example,
        registered_model_name=REGISTERED_MODEL if register else None,
        skops_trusted_types=list(trusted_types),
    )
    if not register:
        return None
    version = info.registered_model_version
    if version is None:
        raise RuntimeError(f"The model was logged but not registered as {REGISTERED_MODEL!r}")
    return int(version)


def _require_tracking_uri() -> None:
    """Fail early when MLFLOW_TRACKING_URI is not set, instead of reading an empty ./mlruns."""
    if not os.getenv("MLFLOW_TRACKING_URI"):
        # Without it mlflow silently uses ./mlruns, which has none of the registered versions
        raise RuntimeError("MLFLOW_TRACKING_URI is not set (dev: http://localhost:5000, see .env.example)")


def resolve_version(version: str | None = None, alias: str | None = None) -> str:
    """The version number of flight-delay given either a number or an alias (champion, challenger)."""
    _require_tracking_uri()
    if (version is None) == (alias is None):
        raise ValueError("Give exactly one of version and alias")
    if alias is not None:
        return str(MlflowClient().get_model_version_by_alias(REGISTERED_MODEL, alias).version)
    return str(version)


def version_run(version: str) -> str:
    """The id of the training run that logged a registered version."""
    _require_tracking_uri()
    run_id = MlflowClient().get_model_version(REGISTERED_MODEL, str(version)).run_id
    if run_id is None:
        raise RuntimeError(f"{REGISTERED_MODEL} v{version} has no training run")
    return run_id


def run_params(run_id: str) -> dict[str, str]:
    """The params a run logged (log_params), e.g. test_start and test_end."""
    return dict(MlflowClient().get_run(run_id).data.params)


def run_config(run_id: str) -> dict[str, Any]:
    """The train.yaml a run used (log_config): its features and decision rule match the model."""
    return yaml.safe_load(mlflow.artifacts.load_text(f"runs:/{run_id}/train.yaml"))


def load_version(version: str) -> Any:
    """A registered version as the fitted sklearn model (with predict_proba), not the pyfunc wrapper."""
    return mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL}/{version}")


def log_test_evaluation(version: str, report: Mapping[str, Any]) -> None:
    """Add holdout.py's results to the version's own training run, and tag the version.

    The run gets test_<metric> for every metric (next to the fold metrics, which keep their names),
    the confusion matrix as test_confusion_matrix.csv and the whole report as test_evaluation.json.
    The version gets test_macro_f1 and test_expected_cost tags, to compare versions in the registry
    before moving champion by hand.
    """
    missing = [m for m in REQUIRED_METRICS if m not in report["metrics"]]
    if missing:
        raise ValueError(f"Missing D-006 metrics: {missing}")
    run_id = version_run(version)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({f"test_{name}": float(value) for name, value in report["metrics"].items()})
        table = pd.DataFrame(report["confusion"], index=[f"true_{c}" for c in CLASSES],
                             columns=[f"pred_{c}" for c in CLASSES])
        mlflow.log_text(table.to_csv(), "test_confusion_matrix.csv")
        mlflow.log_dict(dict(report), TEST_REPORT)
    client = MlflowClient()
    for name in ("macro_f1", "expected_cost"):
        client.set_model_version_tag(REGISTERED_MODEL, str(version), f"test_{name}",
                                     f"{report['metrics'][name]:.4f}")


def log_version_dict(version: str, data: Mapping[str, Any], name: str) -> None:
    """Attach a JSON document to a registered version's training run (e.g. the drift reference)."""
    with mlflow.start_run(run_id=version_run(version)):
        mlflow.log_dict(dict(data), name)


def download_version_files(version: str, names: Sequence[str], dst: str | Path) -> list[Path]:
    """Download artifacts of a registered version's training run into `dst`, one path per name."""
    run_id = version_run(version)
    return [Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=name, dst_path=str(dst)))
            for name in names]


def load_test_evaluation(version: str) -> dict[str, Any] | None:
    """Load a version's Holdout report, or return None if Holdout has not logged one."""
    run_id = version_run(version)
    if TEST_REPORT not in {artifact.path for artifact in MlflowClient().list_artifacts(run_id)}:
        return None

    path = Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=TEST_REPORT))
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise TypeError(f"{TEST_REPORT} for model version {version} must contain a JSON object")
    return report


def log_comparison(report: Mapping[str, Any], table: str) -> None:
    """Save one Holdout, the candidate and the champion on the same flights, as its own run.

    In its own experiment, never in the champion's run: there it would replace the champion's own
    test score, which the monitoring uses as the baseline. Scores only compare within one run, since
    each retraining moves the test dates.
    """
    candidate, champion = report["candidate"], report["champion"]
    mlflow.set_experiment(COMPARISON_EXPERIMENT)
    name = f"v{candidate['version']}-vs-v{champion['version']}-{datetime.now():%Y%m%d-%H%M}"
    with mlflow.start_run(run_name=name, tags={"data_version": report["data_version"], "author": _author(),
                                               "git_commit": _git_commit()}):
        mlflow.log_params({"candidate": candidate["version"], "champion": champion["version"],
                           "test_start": report["period"]["start"], "test_end": report["period"]["end"],
                           "flights": report["flights"]})
        for metric, value in candidate["metrics"].items():
            mlflow.log_metrics({f"candidate_{metric}": value, f"champion_{metric}": champion["metrics"][metric],
                                f"diff_{metric}": value - champion["metrics"][metric]})
        mlflow.log_dict(dict(report), "comparison.json")
        mlflow.log_text(table, "comparison.md")


def last_test_end(split_strategy: str) -> date | None:
    """The last test day of the newest registered version with this split strategy, or None if there is none."""
    _require_tracking_uri()
    versions = MlflowClient().search_model_versions(f"name = '{REGISTERED_MODEL}'")
    for version in sorted(versions, key=lambda v: int(v.version), reverse=True):
        params = run_params(version.run_id) if version.run_id else {}
        if params.get("split_strategy") == split_strategy:
            return date.fromisoformat(params["test_end"])
    return None


def alias_version(alias: str) -> str | None:
    """The version an alias points at, or None if the alias is not set yet."""
    _require_tracking_uri()
    try:
        return str(MlflowClient().get_model_version_by_alias(REGISTERED_MODEL, alias).version)
    except MlflowException:
        return None


def set_challenger(version: str) -> bool:
    """Point challenger at a version just tested. Returns False, moving nothing, if it is the champion.

    Testing the champion (to give it test numbers) must not make it its own challenger.
    """
    if alias_version(CHAMPION_ALIAS) == str(version):
        return False
    MlflowClient().set_registered_model_alias(REGISTERED_MODEL, CHALLENGER_ALIAS, str(version))
    return True


def promote_challenger() -> tuple[str, str | None]:
    """Move champion to the current challenger. Returns the new and the previous champion versions.

    Only the challenger can be promoted, only once it has test numbers and passed its staging deploy
    (D-023), and not if it already is the champion. The new champion gets a previous_champion tag,
    so a rollback knows where to go back.
    """
    challenger = alias_version(CHALLENGER_ALIAS)
    if challenger is None:
        raise RuntimeError("No challenger to promote: test a version first (Holdout)")
    client = MlflowClient()
    tags = client.get_model_version(REGISTERED_MODEL, challenger).tags
    if TESTED_TAG not in tags:
        raise RuntimeError(f"Challenger v{challenger} has no test numbers: run Holdout on it first")
    if STAGED_TAG not in tags:
        raise RuntimeError(f"Challenger v{challenger} has not passed a staging deploy: run Deploy to staging")
    previous = alias_version(CHAMPION_ALIAS)
    if previous == challenger:
        raise RuntimeError(f"Challenger v{challenger} already is the champion: nothing to promote")
    client.set_model_version_tag(REGISTERED_MODEL, challenger, "previous_champion", previous or "none")
    client.set_registered_model_alias(REGISTERED_MODEL, CHAMPION_ALIAS, challenger)
    return challenger, previous


def export_version(version: str, out: str | Path) -> Path:
    """Write a registered version as a folder the API serves without MLflow (MLmodel + .model_version).

    The API on VM3 cannot reach MLflow, so it loads the model from MODEL_PATH (src/api/model.py) and
    reports the version from .model_version. `out` is replaced if it exists. Returns `out`.
    """
    _require_tracking_uri()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=out.parent))
    try:
        downloaded = Path(mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{REGISTERED_MODEL}/{version}", dst_path=str(staging)))
        if not (downloaded / "MLmodel").is_file():
            raise RuntimeError(f"{REGISTERED_MODEL} v{version} downloaded without an MLmodel file")
        if out.exists():
            shutil.rmtree(out)
        shutil.move(str(downloaded), str(out))
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    (out / ".model_version").write_text(f"{version}\n")
    return out


def rollback_champion() -> tuple[str, str]:
    """Move champion back to the version it replaced (its previous_champion tag). Returns (back to, from).

    Used when the deploy of a new champion fails, so MLflow never names a champion that VM3 does
    not serve. The failed version stays challenger, so it can be looked at and promoted again.
    """
    current = alias_version(CHAMPION_ALIAS)
    if current is None:
        raise RuntimeError("No champion to roll back")
    client = MlflowClient()
    previous = client.get_model_version(REGISTERED_MODEL, current).tags.get("previous_champion", "none")
    if previous == "none":
        raise RuntimeError(f"Champion v{current} has no previous champion to go back to")
    client.set_registered_model_alias(REGISTERED_MODEL, CHAMPION_ALIAS, previous)
    client.set_registered_model_alias(REGISTERED_MODEL, CHALLENGER_ALIAS, current)
    return previous, current


def mark_staged(version: str, image: str | None) -> None:
    """Record that `version` passed its staging deploy (with `image`), or with None that it failed.

    Promote requires the mark (promote_challenger), so a model that does not load or answer on VM2,
    or that only works with an older API image, never reaches production. A failed staging deploy
    removes an older mark: the version has to pass again with the current image.
    """
    client = MlflowClient()
    if image is None:
        if STAGED_TAG in client.get_model_version(REGISTERED_MODEL, version).tags:
            client.delete_model_version_tag(REGISTERED_MODEL, version, STAGED_TAG)
    else:
        client.set_model_version_tag(REGISTERED_MODEL, version, STAGED_TAG, image)

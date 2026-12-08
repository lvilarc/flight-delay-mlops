"""Prepare and promote an evaluated MLflow challenger for the VM3 release workflow."""

import argparse
import os
import re
import shutil
import tarfile
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

MODEL_NAME = "flight-delay"
CHALLENGER_ALIAS = "challenger"
CHAMPION_ALIAS = "champion"


def validate_candidate(client: MlflowClient, version: str) -> tuple[str, str]:
    """Require a ready main-branch model that is still the current challenger."""
    if not re.fullmatch(r"[1-9][0-9]*", version):
        raise ValueError("Model version must be a positive integer.")

    candidate = client.get_model_version(MODEL_NAME, version)
    if candidate.status != "READY":
        raise ValueError(
            f"Model version {version} is {candidate.status}, not READY."
        )

    challenger = client.get_model_version_by_alias(MODEL_NAME, CHALLENGER_ALIAS)
    if str(challenger.version) != version:
        raise ValueError(
            f"Model version {version} is no longer the current challenger "
            f"(current challenger: {challenger.version})."
        )

    run = client.get_run(candidate.run_id)
    branch = run.data.tags.get("git_branch")
    if branch != "main":
        raise ValueError(
            f"Model version {version} was trained from branch {branch!r}; "
            "only models trained from main can be promoted."
        )

    try:
        champion = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    except MlflowException as exc:
        raise RuntimeError(
            "A current champion is required so a failed deployment can be rolled back."
        ) from exc

    if str(champion.version) == version:
        raise ValueError(f"Model version {version} is already the champion.")

    return str(champion.version), candidate.run_id


def prepare(args: argparse.Namespace) -> None:
    client = MlflowClient()
    previous_champion, run_id = validate_candidate(client, args.version)
    model_uri = f"models:/{MODEL_NAME}/{args.version}"
    downloaded = Path(mlflow.artifacts.download_artifacts(artifact_uri=model_uri))
    if not (downloaded / "MLmodel").is_file():
        raise RuntimeError(f"Downloaded model artifact has no MLmodel file: {downloaded}")

    archive_path = Path(args.output)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="flight-model-release-") as temp_dir:
        model_dir = Path(temp_dir) / "model"
        shutil.copytree(downloaded, model_dir)
        (model_dir / ".model_version").write_text(f"{args.version}\n", encoding="utf-8")
        (model_dir / ".run_id").write_text(f"{run_id}\n", encoding="utf-8")

        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(model_dir, arcname=".")

    if args.github_output:
        with Path(args.github_output).open("a", encoding="utf-8") as output:
            output.write(f"model_version={args.version}\n")
            output.write(f"previous_champion={previous_champion}\n")

    print(
        f"Prepared {MODEL_NAME} version {args.version} "
        f"(run {run_id}); previous champion is {previous_champion}."
    )


def promote_candidate(
    client: MlflowClient, version: str, expected_previous: str
) -> str:
    previous_champion, _ = validate_candidate(client, version)
    if previous_champion != expected_previous:
        raise RuntimeError(
            f"The champion changed after release preparation "
            f"(expected {expected_previous}, found {previous_champion}); refusing to promote."
        )
    client.set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, version)
    return previous_champion


def restore_champion(
    client: MlflowClient, version: str, expected_current: str
) -> None:
    current_champion = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    if str(current_champion.version) != expected_current:
        raise RuntimeError(
            f"The champion changed during rollback "
            f"(expected {expected_current}, found {current_champion.version}); refusing to overwrite it."
        )
    model_version = client.get_model_version(MODEL_NAME, version)
    if model_version.status != "READY":
        raise ValueError(
            f"Cannot restore champion to version {version}: status is {model_version.status}."
        )
    client.set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, version)


def promote(args: argparse.Namespace) -> None:
    client = MlflowClient()
    previous_champion = promote_candidate(
        client, args.version, args.expected_previous
    )
    print(
        f"Promoted {MODEL_NAME} version {args.version} to {CHAMPION_ALIAS}; "
        f"previous champion was {previous_champion}."
    )


def restore(args: argparse.Namespace) -> None:
    client = MlflowClient()
    restore_champion(client, args.version, args.expected_current)
    print(f"Restored {MODEL_NAME} {CHAMPION_ALIAS} to version {args.version}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--version", required=True)
    prepare_parser.add_argument("--output", required=True)
    prepare_parser.add_argument("--github-output")
    prepare_parser.set_defaults(func=prepare)

    promote_parser = subparsers.add_parser("promote")
    promote_parser.add_argument("--version", required=True)
    promote_parser.add_argument("--expected-previous", required=True)
    promote_parser.set_defaults(func=promote)

    restore_parser = subparsers.add_parser("restore")
    restore_parser.add_argument("--version", required=True)
    restore_parser.add_argument("--expected-current", required=True)
    restore_parser.set_defaults(func=restore)

    args = parser.parse_args()
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        parser.error("MLFLOW_TRACKING_URI must be set.")
    mlflow.set_tracking_uri(tracking_uri)
    args.func(args)


if __name__ == "__main__":
    main()

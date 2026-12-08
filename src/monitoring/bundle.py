"""The files the monitoring job needs about the served model, fetched from MLflow into one folder.

A model version carries two monitoring files in its training run:

- test_evaluation.json (src/training/holdout.py): its scores on the test period, the baseline
  that production performance is compared with (D-014, D-016), and its predicted class shares,
  the reference of the prediction drift (D-015);
- drift_reference.json (src/monitoring/reference.py): what its training flights looked like,
  the reference of the feature drift and of the never-seen values (D-015).

VM3 cannot reach MLflow (VM1), so the folder is copied there next to the model, the same way the
model itself is delivered (D-020). A model_version file says which version the files belong to;
the job compares it with the version the API serves, so a new model never gets checked against
the old one's files.

Usage (needs MLFLOW_TRACKING_URI):

    python -m src.monitoring.bundle --alias champion --out data/monitoring/champion
    scp data/monitoring/champion/* admin@10.17.0.233:/opt/flight-delay-mlops/monitoring/

On VM3 the three files sit directly in /opt/flight-delay-mlops/monitoring, the folder the job
reads; a new champion's files replace the old ones there.
"""

import argparse
import json
from pathlib import Path

from src.training import tracking

FILES = [tracking.TEST_REPORT, tracking.DRIFT_REFERENCE]


def check_versions(folder: Path, version: str) -> None:
    """Fail if a file in the folder was made for another model version than `version`."""
    for name in FILES:
        found = str(json.loads((folder / name).read_text()).get("model_version"))
        if found != version:
            raise ValueError(f"{name} is for model version {found}, expected {version}")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch the monitoring files of a model version from MLflow.")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--version", help="registered version of flight-delay, e.g. 9")
    which.add_argument("--alias", help="alias of the version, e.g. champion")
    parser.add_argument("--out", required=True, help="folder to write the files to")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    version = tracking.resolve_version(args.version, args.alias)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tracking.download_version_files(version, FILES, out)
    check_versions(out, version)
    (out / "model_version").write_text(f"{version}\n")
    print(f"Monitoring files of v{version} written to {out}: {', '.join(FILES)}, model_version")
    return out


if __name__ == "__main__":
    main()

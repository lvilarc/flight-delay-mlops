"""Export a registered model as a folder the API can serve without MLflow (D-022).

VM3 cannot reach MLflow on VM1, so the Deploy workflow exports the champion on VM1 and copies the
folder to VM3, where the API loads it from MODEL_PATH. The folder is the MLflow model itself
(MLmodel, the skops pipeline, its environment files) plus .model_version, which the API reports in
/health so the deploy can check the right version is being served.

Usage (needs MLFLOW_TRACKING_URI):

    python -m src.training.export --alias champion --out /tmp/export/model
    python -m src.training.export --version 9 --out /tmp/export/model
"""

import argparse
from pathlib import Path

from src.training import tracking


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command line: --version or --alias, and the folder to write the model to."""
    parser = argparse.ArgumentParser(description="Export a registered model to a folder the API can serve.")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--version", help="registered version of flight-delay, e.g. 9")
    which.add_argument("--alias", help="alias of the version, e.g. champion")
    parser.add_argument("--out", required=True, help="folder to write the model to (replaced if it exists)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> str:
    """Export the version and print where it went. Returns the version number."""
    args = parse_args(argv)
    version = tracking.resolve_version(args.version, args.alias)
    out = tracking.export_version(version, Path(args.out))
    print(f"{tracking.REGISTERED_MODEL} v{version} exported to {out}")
    return version


if __name__ == "__main__":
    main()

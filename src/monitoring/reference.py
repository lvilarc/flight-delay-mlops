"""The drift reference: what the training flights looked like, saved with the model (D-015).

The monitoring job compares each window of production flights with this file, so it records,
for the days the model version was trained on:

- per drift feature, its binning, the decile edges when it has some, and the share of flights
  per bin;
- per categorical feature, the values seen in training, to count never-seen values.

The training days come from the version's own run (its train_start/train_end params), and the
reference is logged into that run as drift_reference.json, next to the test evaluation of
src/training/holdout.py. Each model version then carries both files the monitoring needs.

Usage (needs MLFLOW_TRACKING_URI and the raw data of the training period):

    python -m src.monitoring.reference --version 9
    python -m src.monitoring.reference --alias challenger --out data/monitoring/reference.json
"""

import argparse
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.monitoring import drift
from src.training import dataset, tracking

CATEGORICAL = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST", "ORIGIN_STATE_ABR", "DEST_STATE_ABR"]


def build_reference(flights: pd.DataFrame) -> dict[str, Any]:
    """Bins and shares of every drift feature, and the known values of the categoricals."""
    features = {}
    for feature, how in drift.BINNING.items():
        edges = drift.decile_edges(flights[feature]) if how == "decile" else None
        features[feature] = {
            "binning": how,
            "edges": edges,
            "shares": drift.shares(drift.to_bins(flights[feature], how, edges)),
        }
    known = {col: sorted(str(value) for value in flights[col].dropna().unique()) for col in CATEGORICAL}
    return {"flights": len(flights), "features": features, "known_values": known}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the drift reference of a model version and log it to MLflow.")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--version", help="registered version of flight-delay, e.g. 9")
    which.add_argument("--alias", help="alias of the version, e.g. challenger or champion")
    parser.add_argument("--out", help="also write the reference to this JSON file")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    version = tracking.resolve_version(args.version, args.alias)
    run_id = tracking.version_run(version)
    params = tracking.run_params(run_id)
    period = (date.fromisoformat(params["train_start"]), date.fromisoformat(params["train_end"]))

    print(f"Loading the training flights of v{version}, {period[0]}..{period[1]}...", flush=True)
    flights = dataset.load_period(period, list(drift.BINNING))
    reference = {
        "model_version": version,
        "run_id": run_id,
        "period": {"start": str(period[0]), "end": str(period[1])},
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **build_reference(flights),
    }
    tracking.log_version_dict(version, reference, tracking.DRIFT_REFERENCE)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(reference, indent=1))
    print(f"{reference['flights']:,} flights, reference logged to run {run_id} as {tracking.DRIFT_REFERENCE}")
    return reference


if __name__ == "__main__":
    main()

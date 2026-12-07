"""The drift reference: what the training flights looked like, saved as JSON (D-015).

The monitoring job compares each window of production flights with this file, so it records,
for the period the served model was trained on:

- per drift feature, its binning, the decile edges when it has some, and the share of flights
  per bin;
- per categorical feature, the values seen in training, to count never-seen values.

Usage (defaults: the training period of configs/train.yaml, as train.py computes it):

    python -m src.monitoring.reference --model-version 9 --out data/monitoring/reference-v9.json

Pass --start and --end to use another period, e.g. the train_start / train_end params of the
model's MLflow run.
"""

import argparse
import json
from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.monitoring import drift
from src.training import dataset, splits
from src.training.paths import PROJECT_ROOT
from src.training.splits import Period

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "train.yaml"
CATEGORICAL = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST", "ORIGIN_STATE_ABR", "DEST_STATE_ABR"]


def training_period(config: Mapping[str, Any], raw_dir: Path = dataset.RAW_DIR) -> Period:
    """The days the registered model trains on, computed the same way as train.py."""
    split = config["split"]
    available = splits.validate_data_cutoff(dataset.available_days(raw_dir), date.fromisoformat(split["data_end"]))
    return splits.make_plan(split["strategy"], available, split["n_folds"], split["test_ratio"]).final_train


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
    parser = argparse.ArgumentParser(description="Build the drift reference from the training data.")
    parser.add_argument("--out", required=True, help="JSON file to write")
    parser.add_argument("--model-version", help="registered model version the reference belongs to")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="training config (default: configs/train.yaml)")
    parser.add_argument("--start", type=date.fromisoformat, help="first training day (default: from the config)")
    parser.add_argument("--end", type=date.fromisoformat, help="last training day (default: from the config)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text())
    start, end = training_period(config)
    period = (args.start or start, args.end or end)

    print(f"Loading the training flights of {period[0]}..{period[1]}...", flush=True)
    flights = dataset.load_period(period, list(drift.BINNING))
    reference = {
        "model_version": args.model_version,
        "period": {"start": str(period[0]), "end": str(period[1])},
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **build_reference(flights),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reference, indent=1))
    print(f"{reference['flights']:,} flights, reference written to {out}")
    return reference


if __name__ == "__main__":
    main()

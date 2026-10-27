"""Train one model from configs/train.yaml and log it to MLflow (D-006).

Usage:
    python -m src.training.train
    python -m src.training.train --config configs/train.yaml model=logreg models.logreg.C=0.1

Overrides (key=value) change the config for this run only; the file on disk is not touched.
Keys are dotted paths into the yaml, values are read as yaml (31 -> int, [A, B] -> list).
The run logs the config after overrides, so MLflow records what was really used.

Needs MLFLOW_TRACKING_URI (dev: http://localhost:5000).
"""

import argparse
import time
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.training import dataset, evaluate, tracking
from src.training.models import build_pipeline, fit_params, get_spec
from src.training.paths import PROJECT_ROOT

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "train.yaml"


def apply_override(config: dict[str, Any], item: str) -> None:
    """Apply one key=value override to the config, in place.

    The key must already exist in the config, so a typo like `sed=1` fails instead of being ignored.
    The only exception is a new param inside a model block (models.<name>.<param>), since the defaults
    don't list every param a model has; build_model checks those against the model itself.
    """
    if "=" not in item:
        raise ValueError(f"Override {item!r} must look like key=value, e.g. models.lgbm.num_leaves=31")
    path, raw_value = item.split("=", 1)
    keys = path.split(".")

    node: Any = config
    for depth, key in enumerate(keys[:-1], start=1):
        if not isinstance(node, dict) or key not in node:
            raise KeyError(f"Override {item!r}: {'.'.join(keys[:depth])!r} is not in the config")
        node = node[key]

    leaf = keys[-1]
    new_model_param = len(keys) == 3 and keys[0] == "models"
    if not isinstance(node, dict) or (leaf not in node and not new_model_param):
        raise KeyError(f"Override {item!r}: {path!r} is not in the config")
    node[leaf] = yaml.safe_load(raw_value)


def load_config(path: str | Path, overrides: list[str]) -> dict[str, Any]:
    """Read the yaml config and apply the overrides in order."""
    config = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        apply_override(config, item)
    return config


def date_range(df: pd.DataFrame) -> tuple[date, date]:
    """First and last FL_DATE of a split."""
    return df.FL_DATE.min().date(), df.FL_DATE.max().date()


def input_example(X: pd.DataFrame) -> pd.DataFrame:
    """A few rows typed as the API sends them: text for categories, int64 for whole numbers, float64 otherwise.

    MLflow stores it with the model and derives the input schema from it. The schema is strict
    (it refuses int64 for a float64 column), so these must match src/api/schemas.py.
    """
    example = X.head(5).copy()
    for col in example.columns:
        dtype = example[col].dtype
        if isinstance(dtype, pd.CategoricalDtype):
            example[col] = example[col].astype(str)
        else:
            example[col] = example[col].astype("int64" if pd.api.types.is_integer_dtype(dtype) else "float64")
    return example


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command line: an optional --config path and any number of key=value overrides."""
    parser = argparse.ArgumentParser(description="Train one model and log it to MLflow.")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="training config (default: configs/train.yaml)")
    parser.add_argument("overrides", nargs="*", help="key=value changes for this run, e.g. model=logreg")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Load the config, train on the train split, score on validation, log everything. Returns the model version."""
    args = parse_args(argv)
    config = load_config(args.config, args.overrides)

    name, seed = config["model"], config["seed"]
    features: list[str] = config["features"]
    if name not in config["models"]:
        raise ValueError(f"model: {name!r} has no block under models (blocks: {sorted(config['models'])})")
    params = config["models"][name]

    # Check features and params before the slow part (loading the data)
    groups = dataset.feature_groups(features)
    pipeline = build_pipeline(name, params, seed, groups)
    raw_dir = dataset.RAW_DIR

    with tracking.start_run(name, raw_dir) as run:
        print(f"Run {run.info.run_name}: loading data...", flush=True)
        train = dataset.load_split("train", features, raw_dir)
        validation = dataset.load_split("validation", features, raw_dir)
        print(f"  train: {len(train):,} rows, validation: {len(validation):,} rows", flush=True)

        tracking.log_params(name, params, seed, features, dataset.SPLIT_STRATEGY,
                            date_range(train), date_range(validation))
        tracking.log_config(config)

        print(f"Training {name}...", flush=True)
        start = time.perf_counter()
        pipeline.fit(train[features], train["target"], **fit_params(name, groups))
        fit_seconds = time.perf_counter() - start
        del train                                   # free memory before predicting

        predicted = pipeline.predict(validation[features])
        metrics = evaluate.classification_metrics(validation["target"], predicted)
        tracking.log_metrics({**metrics, "fit_seconds": fit_seconds})
        tracking.log_confusion_matrix(evaluate.confusion(validation["target"], predicted))
        version = tracking.log_model(pipeline, input_example(validation.filter(items=features)),
                                     get_spec(name).skops_trusted_types)

    print(f"Trained in {fit_seconds:.0f}s: macro_f1={metrics['macro_f1']:.3f}, "
          f"recall_severe_delay={metrics['recall_severe_delay']:.3f}, "
          f"registered {tracking.REGISTERED_MODEL} v{version} as {tracking.CHALLENGER_ALIAS}")
    return version


if __name__ == "__main__":
    main()

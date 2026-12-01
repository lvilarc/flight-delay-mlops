"""Train one model from configs/train.yaml and log it to MLflow (D-006).

The split comes from the `split` block (src/training/splits.py). With calendar the run trains once
and registers that model. With expanding or blocked every fold is trained and scored in its own
nested run, the parent run gets the mean over the folds, and the registered model is trained
again on the whole development period. The test period is never loaded here.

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
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.training import dataset, decision, evaluate, splits, tracking
from src.training import features as features_module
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


def model_inputs(config: dict[str, Any]) -> list[str]:
    """The columns the saved model takes: the features, plus FL_DATE when there are derived blocks (D-018)."""
    return [*config["features"], features_module.DATE] if config["derived"]["blocks"] else list(config["features"])


def history_only(config: dict[str, Any]) -> list[str]:
    """The history-only columns to load: ACTUAL_ELAPSED_TIME when the PADDING block is on."""
    return [features_module.HISTORY_ONLY] if "PADDING" in config["derived"]["blocks"] else []


def split_burn_in(train: pd.DataFrame, months: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The first `months` of `train` (sorted by FL_DATE), kept as history only, and the training rows after.

    Strict past (D-018): the derived columns of a training row come from the days before it, so the
    first days would have almost none. Their flights feed the history but are not training rows.
    """
    cut = train.FL_DATE.iloc[0].normalize() + pd.DateOffset(months=months)
    first = int(train.FL_DATE.searchsorted(cut))
    if first == len(train):
        raise ValueError(f"derived.burn_in_months={months} leaves no training rows in "
                         f"{train.FL_DATE.iloc[0].date()}..{train.FL_DATE.iloc[-1].date()}")
    return train.iloc[:first], train.iloc[first:]


def fit(config: dict[str, Any], groups: dict[str, list[str]], train: pd.DataFrame) -> tuple[Any, float]:
    """A new model for the config fitted on `train`, and how many seconds the fit took.

    The model is the pipeline wrapped with the decision rule (D-011). Each fold and the final model
    get a new one, so nothing learned in one fold leaks into the next. With derived blocks (D-018)
    the burn-in months of `train` are passed as history only, with ACTUAL_ELAPSED_TIME beside X.
    """
    name, derived = config["model"], config["derived"]
    pipeline = build_pipeline(name, config["models"][name], config["seed"], groups, derived)
    model = decision.DecisionClassifier(pipeline, **config["decision"])
    params = fit_params(name, groups)
    if derived["blocks"]:
        prior, train = split_burn_in(train, derived["burn_in_months"])
        params["derived__prior"] = prior
        params["derived__actual_elapsed"] = train.get(features_module.HISTORY_ONLY)
    start = time.perf_counter()
    model.fit(train[model_inputs(config)], train["target"], **params)
    return model, time.perf_counter() - start


def score(model: Any, config: dict[str, Any], validation: pd.DataFrame) -> tuple[dict[str, float], list[list[int]]]:
    """D-006 and D-011 metrics and the confusion matrix of the model on `validation`."""
    y_true = validation["target"]
    proba = model.predict_proba(validation[model_inputs(config)])
    predicted = model.decide(proba)
    metrics = {
        **evaluate.decision_metrics(y_true, predicted, proba, model.classes_, config["decision"]["cost"]),
        **evaluate.classification_metrics(y_true, predicted),
    }
    return metrics, evaluate.confusion(y_true, predicted)


def input_example(X: pd.DataFrame) -> pd.DataFrame:
    """A few rows typed as the API sends them: text for categories and dates (ISO), int64 for whole numbers,
    float64 otherwise.

    MLflow stores it with the model and derives the input schema from it. The schema is strict
    (it refuses int64 for a float64 column), so these must match src/api/schemas.py.
    """
    example = X.head(5).copy()
    for col in example.columns:
        dtype = example[col].dtype
        if isinstance(dtype, pd.CategoricalDtype):
            example[col] = example[col].astype(str)
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            example[col] = example[col].dt.strftime("%Y-%m-%d")      # FL_DATE as the API normalizes it
        else:
            example[col] = example[col].astype("int64" if pd.api.types.is_integer_dtype(dtype) else "float64")
    return example


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command line: an optional --config path and any number of key=value overrides."""
    parser = argparse.ArgumentParser(description="Train one model and log it to MLflow.")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="training config (default: configs/train.yaml)")
    parser.add_argument("--no-register", action="store_true",
                        help="log the model in the run but do not register it or move challenger "
                             "(experiments from a branch, D-019)")
    parser.add_argument("overrides", nargs="*", help="key=value changes for this run, e.g. model=logreg")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int | None:
    """Load the config, measure it on the plan's folds, register the final model, log everything.

    Returns the registered model version, or None with --no-register.
    """
    args = parse_args(argv)
    config = load_config(args.config, args.overrides)

    name, seed = config["model"], config["seed"]
    features: list[str] = config["features"]
    if name not in config["models"]:
        raise ValueError(f"model: {name!r} has no block under models (blocks: {sorted(config['models'])})")
    params = config["models"][name]

    # Check features, params, the decision rule and the split before the slow part (loading the data)
    groups = dataset.feature_groups(features)
    features_module.check(config["derived"]["blocks"], features)
    build_pipeline(name, params, seed, groups, config["derived"])
    decision.check(config["decision"])
    raw_dir = dataset.RAW_DIR
    split = config["split"]
    plan = splits.make_plan(split["strategy"], dataset.available_days(raw_dir), split["n_folds"], split["test_ratio"])

    with tracking.start_run(name, raw_dir) as run:
        print(f"Run {run.info.run_name}: loading {plan.development[0]}..{plan.development[1]}...", flush=True)
        data = dataset.load_period(plan.development, features, raw_dir, history_only(config))
        print(f"  {len(data):,} rows, {plan.strategy} split with {len(plan.folds)} fold(s)", flush=True)

        tracking.log_params(name, params, seed, features, plan.strategy, len(plan.folds),
                            plan.final_train, plan.validation_span, plan.test)
        tracking.log_decision(config["decision"])
        tracking.log_derived(config["derived"])
        tracking.log_config(config)

        if len(plan.folds) == 1:                    # calendar: one holdout, its model is the one registered
            fold = plan.folds[0]
            print(f"Training {name} on {fold.train[0]}..{fold.train[1]}...", flush=True)
            model, fit_seconds = fit(config, groups, dataset.rows_in(data, fold.train))
            metrics, matrix = score(model, config, dataset.rows_in(data, fold.validation))
            metrics["fit_seconds"] = fit_seconds
        else:
            fold_metrics, fold_matrices = [], []
            for number, fold in enumerate(plan.folds, start=1):
                print(f"Fold {number}/{len(plan.folds)}: train {fold.train[0]}..{fold.train[1]}, "
                      f"validation {fold.validation[0]}..{fold.validation[1]}", flush=True)
                with tracking.start_fold_run(number, fold.train, fold.validation):
                    fold_model, fit_seconds = fit(config, groups, dataset.rows_in(data, fold.train))
                    scores, fold_matrix = score(fold_model, config, dataset.rows_in(data, fold.validation))
                    del fold_model                  # folds only measure the config
                    tracking.log_metrics({**scores, "fit_seconds": fit_seconds})
                    tracking.log_confusion_matrix(fold_matrix)
                print(f"  expected_cost={scores['expected_cost']:.3f}, macro_f1={scores['macro_f1']:.3f}", flush=True)
                fold_metrics.append({**scores, "fit_seconds": fit_seconds})
                fold_matrices.append(fold_matrix)
            metrics = evaluate.mean_over_folds(fold_metrics)
            matrix = evaluate.sum_confusions(fold_matrices)

            print(f"Training the final {name} on {plan.final_train[0]}..{plan.final_train[1]}...", flush=True)
            model, final_seconds = fit(config, groups, dataset.rows_in(data, plan.final_train))
            metrics["final_fit_seconds"] = final_seconds

        tracking.log_metrics(metrics)
        tracking.log_confusion_matrix(matrix)
        example = input_example(data.filter(items=model_inputs(config)))
        del data                                    # free memory before logging the model
        trusted = [*get_spec(name).skops_trusted_types, decision.TRUSTED_TYPE]
        if config["derived"]["blocks"]:
            trusted.append(features_module.TRUSTED_TYPE)
        version = tracking.log_model(model, example, trusted, register=not args.no_register)

    registered = ("not registered (--no-register)" if version is None
                  else f"registered {tracking.REGISTERED_MODEL} v{version} as {tracking.CHALLENGER_ALIAS}")
    spread = f" (std {metrics['expected_cost_std']:.3f} over {len(plan.folds)} folds)" if len(plan.folds) > 1 else ""
    print(f"expected_cost={metrics['expected_cost']:.3f}{spread}, macro_f1={metrics['macro_f1']:.3f}, "
          f"precision_severe_delay={metrics['precision_severe_delay']:.3f}, {registered}")
    return version


if __name__ == "__main__":
    main()

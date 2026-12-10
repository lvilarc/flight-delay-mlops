"""Compare one historical aggregate against the current model offline; never log/register a model.

Examples:
    python -m src.training.history_experiment --variant baseline models.lgbm.class_weight=balanced decision.rule=argmax
    python -m src.training.history_experiment --variant origin-7d models.lgbm.class_weight=balanced decision.rule=argmax
"""

import argparse
from typing import Any

import mlflow

from src.training import (
    dataset,
    decision,
    evaluate,
    history_features,
    splits,
    tracking,
    train,
)
from src.training.paths import PROJECT_ROOT

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "train.yaml"
VARIANTS = (
    "baseline",
    *(
        f"{group}-{window}"
        for group in history_features.GROUP_COLUMNS
        for window in history_features.WINDOW_DAYS
    ),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate one historical feature variant without registering a model."
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="training config (default: configs/train.yaml)",
    )
    parser.add_argument(
        "--variant",
        choices=VARIANTS,
        required=True,
        help="baseline or one entity/window pair",
    )
    parser.add_argument(
        "--smoothing",
        type=float,
        default=history_features.SMOOTHING,
        help="virtual prior flights used to shrink rare-group estimates (default: 20)",
    )
    parser.add_argument(
        "overrides", nargs="*", help="training config key=value overrides"
    )
    return parser.parse_args(argv)


def run(argv: list[str] | None = None) -> tuple[str, dict[str, float]]:
    """Run expanding-fold evaluation and return its MLflow run ID and mean validation metrics."""
    args = parse_args(argv)
    config = train.load_config(args.config, args.overrides)
    model_name = config["model"]
    if model_name != "lgbm":
        raise ValueError("history experiments currently require model=lgbm")
    if config["models"][model_name].get("class_weight") != "balanced":
        raise ValueError(
            "Set models.lgbm.class_weight=balanced for a comparable macro-F1 experiment"
        )
    if config["decision"]["rule"] != "argmax":
        raise ValueError("Set decision.rule=argmax to match the macro-F1 baseline")
    decision.check(config["decision"])
    if args.smoothing < 0:
        raise ValueError("--smoothing must be non-negative")

    variant_group, variant_window = _variant_parts(args.variant)
    raw_dir = dataset.RAW_DIR
    split = config["split"]
    plan = splits.make_plan(
        split["strategy"],
        dataset.available_days(raw_dir),
        split["n_folds"],
        split["test_ratio"],
    )
    if plan.strategy != "expanding" or len(plan.folds) < 2:
        raise ValueError(
            "History-feature comparisons require an expanding split with at least two folds"
        )

    base_features: list[str] = config["features"]
    base_groups = dataset.feature_groups(base_features)
    history_columns = (
        history_features.feature_columns(variant_group, variant_window)
        if variant_group is not None and variant_window is not None
        else []
    )
    experiment_config: dict[str, Any] = {
        **config,
        "features": [*base_features, *history_columns],
    }
    experiment_groups = {name: list(columns) for name, columns in base_groups.items()}
    experiment_groups["numeric"].extend(history_columns)
    train.build_pipeline(
        model_name, config["models"][model_name], config["seed"], experiment_groups
    )

    history_only = ["ARR_DELAY"] if history_columns else []
    with tracking.start_run(f"{model_name}-history-{args.variant}", raw_dir) as run:
        mlflow.set_tags(
            {
                "purpose": "offline-history-feature-experiment",
                "production_candidate": "false",
            }
        )
        print(
            f"Run {run.info.run_name}: loading {plan.development[0]}..{plan.development[1]}...",
            flush=True,
        )
        data = dataset.load_period(
            plan.development, base_features, raw_dir, history_only=history_only
        )
        if history_columns:
            data[history_columns] = history_features.build_features(
                data, variant_group, variant_window, smoothing=args.smoothing
            )
        print(
            f"  {len(data):,} rows, {plan.strategy} split with {len(plan.folds)} folds",
            flush=True,
        )

        mlflow.log_params(
            {
                "model": model_name,
                **config["models"][model_name],
                "seed": config["seed"],
                "features": ",".join(experiment_config["features"]),
                "split_strategy": plan.strategy,
                "n_folds": len(plan.folds),
                "decision_rule": config["decision"]["rule"],
                "history_variant": args.variant,
                "history_smoothing": args.smoothing,
            }
        )
        tracking.log_decision(config["decision"])
        tracking.log_config(config)
        mlflow.log_dict(
            {
                "variant": args.variant,
                "history_features": history_columns,
                "smoothing": args.smoothing,
                "availability_assumption": "outcomes are usable from the day after FL_DATE",
                "base_train_config": config,
            },
            "history_experiment.yaml",
        )

        fold_metrics: list[dict[str, float]] = []
        fold_matrices: list[list[list[int]]] = []
        for number, fold in enumerate(plan.folds, start=1):
            print(
                f"Fold {number}/{len(plan.folds)}: train {fold.train[0]}..{fold.train[1]}, "
                f"validation {fold.validation[0]}..{fold.validation[1]}",
                flush=True,
            )
            with tracking.start_fold_run(number, fold.train, fold.validation):
                fold_model, fit_seconds = train.fit(
                    experiment_config,
                    experiment_groups,
                    dataset.rows_in(data, fold.train),
                )
                metrics, matrix = train.score(
                    fold_model,
                    experiment_config,
                    dataset.rows_in(data, fold.validation),
                )
                metrics["fit_seconds"] = fit_seconds
                tracking.log_metrics(metrics)
                tracking.log_confusion_matrix(matrix)
            print(f"  macro_f1={metrics['macro_f1']:.3f}", flush=True)
            fold_metrics.append(metrics)
            fold_matrices.append(matrix)

        mean_metrics = evaluate.mean_over_folds(fold_metrics)
        tracking.log_metrics(mean_metrics)
        tracking.log_confusion_matrix(evaluate.sum_confusions(fold_matrices))
        del data

    return run.info.run_id, mean_metrics


def main(argv: list[str] | None = None) -> int:
    run_id, metrics = run(argv)
    print(
        f"macro_f1={metrics['macro_f1']:.4f} (research only; no model was logged or registered; run={run_id})"
    )
    return 0


def _variant_parts(variant: str) -> tuple[str | None, str | None]:
    if variant == "baseline":
        return None, None
    group, window = variant.rsplit("-", 1)
    if (
        group not in history_features.GROUP_COLUMNS
        or window not in history_features.WINDOW_DAYS
    ):
        raise ValueError(f"Unknown history variant: {variant}")
    return group, window


if __name__ == "__main__":
    main()

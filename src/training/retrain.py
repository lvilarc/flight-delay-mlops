"""Train the model in production again with the newest data (D-024).

Same model, newer data: the features, params, seed and decision rule are copied from the champion's
own run, so a different score can only come from the data. There are no folds, because there is no
setting to choose: one fit, on

- all of data/raw (2022-2023), including the 2023 days the champion kept for its test;
- every labelled live flight before the test dates, each one counting as `retrain.live_weight`.

The test is the newest `retrain.test_dates` labelled flight dates. They are never trained on, not
even after the test: the model tested is the one deployed. At the next retraining they move into the
training data and newer dates take their place.

The new version is registered and moves no alias. Holdout then scores it and the champion on the
same test flights, and Promote stays a person's decision (D-006).

Usage (needs MLFLOW_TRACKING_URI, data/raw and data/live/flights.csv):

    python -m src.training.retrain --reason "performance dropped"
"""

import argparse
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from src.monitoring import windows
from src.training import dataset, decision, live, tracking, train
from src.training.models import get_spec

STRATEGY = "retrain"        # split_strategy param of these runs: how the last one is found


def new_dates(flights: pd.DataFrame, last_test_end: date | None) -> int:
    """How many labelled dates came after the test of the last retraining (all of them if there was none)."""
    return sum(last_test_end is None or day > last_test_end for day in windows.labeled_dates(flights))


def flight_weights(days: pd.Series, last_raw: date, live_weight: float) -> np.ndarray:
    """1 for a flight of data/raw, `live_weight` for a live one (every day after data/raw ends)."""
    return np.where(days > pd.Timestamp(last_raw), float(live_weight), 1.0)


def champion_config(settings: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The champion's version and the config it was trained with, plus today's `retrain` settings."""
    version = tracking.alias_version(tracking.CHAMPION_ALIAS)
    if version is None:
        raise RuntimeError("No champion to retrain: promote a model first")
    config = tracking.run_config(tracking.version_run(version))
    return version, {**config, "retrain": settings}


def main(argv: list[str] | None = None) -> int | None:
    """Retrain the champion and register the result. Returns the new version, or None if there is too little new data."""
    parser = argparse.ArgumentParser(description="Train the champion again with the newest live flights.")
    parser.add_argument("--reason", default="manual", help="why it was started, saved as the run's retrain_reason tag")
    parser.add_argument("--live-version-file", help="DVC file of the live data, attached to the run as live.dvc")
    parser.add_argument("--force", action="store_true", help="retrain even with fewer new dates than min_new_dates")
    args = parser.parse_args(argv)

    settings = train.load_config(train.DEFAULT_CONFIG, [])["retrain"]
    flights = live.read()
    found = new_dates(flights, tracking.last_test_end(STRATEGY))
    if found < settings["min_new_dates"] and not args.force:
        print(f"Not retrained: {found} new labelled dates since the last retraining, {settings['min_new_dates']} needed")
        return None

    champion, config = champion_config(settings)
    name, features = config["model"], config["features"]
    first_raw, last_raw = dataset.available_days(dataset.RAW_DIR)
    train_end, test = live.split_dates(flights, settings["test_dates"])
    del flights

    with tracking.start_run(name, dataset.RAW_DIR) as run:
        print(f"Run {run.info.run_name}: {name} with the settings of v{champion}, "
              f"train {first_raw}..{train_end}, test {test[0]}..{test[1]}", flush=True)
        data = live.load_days((first_raw, train_end), features)
        weights = flight_weights(data["FL_DATE"], last_raw, settings["live_weight"])
        n_live = int((data["FL_DATE"] > pd.Timestamp(last_raw)).sum())
        share = n_live * settings["live_weight"] / weights.sum()
        print(f"  {len(data):,} flights, {n_live:,} of them live: {share:.1%} of the training weight", flush=True)

        tracking.log_params(name, config["models"][name], config["seed"], features, STRATEGY, 0,
                            (first_raw, train_end), None, test)
        tracking.log_decision(config["decision"])
        tracking.log_config(config)
        tracking.log_retraining(champion, args.reason, n_live, settings["live_weight"], args.live_version_file)

        model, seconds = train.fit(config, dataset.feature_groups(features), data, weights)
        tracking.log_fit_seconds(seconds)
        example = train.input_example(data.filter(items=features))
        del data, weights                           # free memory before logging the model
        trusted = [*get_spec(name).skops_trusted_types, decision.TRUSTED_TYPE]
        version = tracking.log_model(model, example, trusted)

    print(f"Trained in {seconds:.0f} s, registered {tracking.REGISTERED_MODEL} v{version}")
    return version


if __name__ == "__main__":
    main()

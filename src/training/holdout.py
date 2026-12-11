"""Score a registered model on its test period, the days training kept out (D-006).

Training picks a config on the folds; the test period is held out to confirm the finalist before
someone promotes it. The champion is scored on the same flights, so the two compare fairly: scores
from different days do not, some days are simply harder. With --challenger (as the Holdout workflow runs it) the version tested also
becomes the challenger, unless it is the champion: the challenger is the version someone chose and
tested. Champion never moves here: promote.py moves it to the challenger, after a person compared
the test numbers of both.

Everything is logged into the version's own training run:

- test_<metric> for every D-006 metric (macro_f1, expected_cost, log_loss, per class...), computed
  with the same functions as the folds, so test and validation numbers compare directly;
- test_evaluation.json: those metrics, the confusion matrix, the share of each predicted and true
  class, and macro_f1 per carrier and per origin airport (the monitoring_groups);
- tags test_macro_f1 and test_expected_cost on the model version, to compare versions in the
  registry.

The comparison with the champion is a run of its own, in the flight-delay-holdout experiment
(tracking.log_comparison): the champion's own test score, the baseline of the monitoring, stays.

The share of predicted classes shows a model that predicts almost one class, which the overall
accuracy hides; the subgroup scores show a model that is better on average but worse for one
carrier or airport. Once a version is champion, the monitoring reads its report as the
baseline that production is compared with (D-014 to D-016).

The test period, features and decision rule come from the run itself (its test_start/test_end
params and its train.yaml), not from today's config, so a version is always scored on the days its
own training kept out. One exception: if the champion trained on those days (a champion retrained on
live data knows all of 2023, D-024), both are scored on the newest labelled live dates instead.

Usage (needs MLFLOW_TRACKING_URI and the raw data of the test period):

    python -m src.training.holdout --version 11 --challenger
    python -m src.training.holdout --alias champion
"""

import argparse
from collections.abc import Sequence
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd
import yaml

from src.training import dataset, evaluate, live, tracking, train
from src.training.labels import CLASSES
from src.training.splits import Period


def monitoring_groups() -> list[str]:
    """The subgroup columns of configs/allowed_columns.yaml (roles.monitoring_groups)."""
    return yaml.safe_load(dataset.COLUMNS_FILE.read_text())["roles"]["monitoring_groups"]


def class_shares(labels: Sequence[str] | pd.Series) -> dict[str, float]:
    """Share of each class, always with the three classes in CLASSES order (0.0 if absent)."""
    counts = pd.Series(labels).astype(str).value_counts(normalize=True)
    return {cls: float(counts.get(cls, 0.0)) for cls in CLASSES}


def group_scores(y_true: pd.Series, y_pred: pd.Series, groups: pd.Series) -> dict[str, dict[str, Any]]:
    """Flight count and macro_f1 of each value of a subgroup column (e.g. each carrier).

    Every value is kept, however small; whoever reads the report decides the minimum size (the
    monitoring uses N >= 200, D-016). macro_f1 is evaluate.py's, which averages the three classes:
    a class with no flight in a group counts as 0, in the test period and in production alike.
    """
    frame = pd.DataFrame({
        "group": groups.astype(str).to_numpy(),
        "true": y_true.astype(str).to_numpy(),
        "pred": y_pred.astype(str).to_numpy(),
    })
    return {
        str(value): {
            "flights": len(rows),
            "macro_f1": evaluate.classification_metrics(rows["true"], rows["pred"])["macro_f1"],
        }
        for value, rows in frame.groupby("group", sort=True)
    }


def evaluate_model(model: Any, config: dict[str, Any], flights: pd.DataFrame,
                   groups: Sequence[str]) -> dict[str, Any]:
    """Every number of the report for `model` on `flights` (with the features, target and groups).

    The metrics are the ones train.score logs for each fold: one predict_proba call, the model's
    own decision rule, then decision_metrics and classification_metrics.
    """
    y_true = flights["target"].astype(str).reset_index(drop=True)
    proba = model.predict_proba(flights[config["features"]])
    y_pred = pd.Series(model.decide(proba)).astype(str)
    metrics = {
        **evaluate.decision_metrics(y_true, y_pred, proba, model.classes_, config["decision"]["cost"]),
        **evaluate.classification_metrics(y_true, y_pred),
    }
    return {
        "flights": len(flights),
        "metrics": metrics,
        "confusion": evaluate.confusion(y_true, y_pred),
        "predicted_shares": class_shares(y_pred),
        "true_shares": class_shares(y_true),
        "subgroups": {
            group: group_scores(y_true, y_pred, flights[group].reset_index(drop=True)) for group in groups
        },
    }


def run_period(params: dict[str, str], part: str) -> Period:
    """The first and last day of a part of a run ("train" or "test"), from its params."""
    return date.fromisoformat(params[f"{part}_start"]), date.fromisoformat(params[f"{part}_end"])


def fair_test(candidate: dict[str, str], champion: dict[str, str] | None) -> Period:
    """The test days: the candidate's own, or the newest live dates if the champion trained on those."""
    test = run_period(candidate, "test")
    if champion is None or run_period(champion, "train")[1] < test[0]:
        return test
    test_dates = train.load_config(train.DEFAULT_CONFIG, [])["retrain"]["test_dates"]
    test = live.split_dates(live.read(), test_dates)[1]
    for who, params in (("candidate", candidate), ("champion", champion)):
        if run_period(params, "train")[1] >= test[0]:
            raise RuntimeError(f"The {who} trained on days of the only test left, {test[0]}..{test[1]}: "
                               f"wait for newer live dates")
    return test


def comparison_table(report: dict[str, Any]) -> str:
    """Both models on the same flights as a Markdown table: the main metrics, then macro-F1 per date."""
    candidate, champion = report["candidate"], report["champion"]
    lines = [f"| | v{champion['version']} (champion) | v{candidate['version']} (candidate) | Difference |",
             "|---|---|---|---|"]

    def add(name: str, old: float, new: float) -> None:
        """One row of the table, with the candidate's difference to the champion."""
        lines.append(f"| {name} | {old:.3f} | {new:.3f} | {new - old:+.3f} |")

    for metric in ("macro_f1", "accuracy", "recall_moderate_delay", "recall_severe_delay", "log_loss"):
        add(metric, champion["metrics"][metric], candidate["metrics"][metric])
    if len(candidate["per_date"]) <= 14:            # a live test; months of dates would bury the metrics
        for day, scores in candidate["per_date"].items():
            add(f"macro_f1 on {day}", champion["per_date"][day]["macro_f1"], scores["macro_f1"])
    return "\n".join(lines)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command line: --version or --alias, and --challenger to mark the version tested."""
    parser = argparse.ArgumentParser(description="Score a registered model on its test period and log it to MLflow.")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--version", help="registered version of flight-delay, e.g. 9")
    which.add_argument("--alias", help="alias of the version, e.g. challenger or champion")
    parser.add_argument("--challenger", action="store_true",
                        help="after scoring, make the version the challenger (not if it is the champion)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Score the version and the champion on the same test, log both, and optionally mark it challenger."""
    args = parse_args(argv)
    version = tracking.resolve_version(args.version, args.alias)
    run_id = tracking.version_run(version)
    params, config = tracking.run_params(run_id), tracking.run_config(run_id)
    champion = tracking.alias_version(tracking.CHAMPION_ALIAS)
    if champion == version:
        champion = None                             # nothing to compare the champion with
    champion_run = tracking.version_run(champion) if champion else None
    period = fair_test(params, tracking.run_params(champion_run) if champion_run else None)
    champion_config = tracking.run_config(champion_run) if champion_run else None
    groups = monitoring_groups()
    columns = [*config["features"], *(champion_config["features"] if champion_config else []), *groups]

    print(f"Loading {tracking.REGISTERED_MODEL} v{version} (run {run_id})...", flush=True)
    model = tracking.load_version(version)
    print(f"Loading the test flights of {period[0]}..{period[1]}...", flush=True)
    flights = live.load_days(period, list(dict.fromkeys(columns)), whole_dates=True)
    flights["date"] = flights["FL_DATE"].dt.strftime("%Y-%m-%d")

    print(f"Scoring {len(flights):,} flights...", flush=True)
    scores = evaluate_model(model, config, flights, [*groups, "date"])
    per_date = scores["subgroups"].pop("date")
    report = {
        "model_version": version,
        "run_id": run_id,
        "period": {"start": str(period[0]), "end": str(period[1])},
        "evaluation_data_version": tracking.data_version(dataset.RAW_DIR),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **scores,
    }
    tracking.log_test_evaluation(version, report)

    if champion and champion_config:
        del model
        print(f"Scoring the champion v{champion} on the same flights...", flush=True)
        # expected_cost with the candidate's matrix for both: with different ones it would not compare
        champion_scores = evaluate_model(tracking.load_version(champion),
                                         {"features": champion_config["features"], "decision": config["decision"]},
                                         flights, ["date"])
        comparison = {
            "period": report["period"],
            "flights": len(flights),
            "data_version": tracking.data_version(dataset.RAW_DIR),
            "candidate": {"version": version, "metrics": scores["metrics"], "per_date": per_date},
            "champion": {"version": champion, "metrics": champion_scores["metrics"],
                         "per_date": champion_scores["subgroups"]["date"]},
        }
        table = comparison_table(comparison)
        tracking.log_comparison(comparison, table)
        print(table)

    metrics = report["metrics"]             # the workflow's summary reads the two lines below
    shares = ", ".join(f"{cls} {share:.1%}" for cls, share in report["predicted_shares"].items())
    print(f"v{version} on the test period: macro_f1={metrics['macro_f1']:.3f}, "
          f"expected_cost={metrics['expected_cost']:.3f}; predicted {shares}. Logged to run {run_id}.")
    if args.challenger:
        if tracking.set_challenger(version):
            print(f"v{version} is now {tracking.CHALLENGER_ALIAS}.")
        else:
            print(f"v{version} is the {tracking.CHAMPION_ALIAS}: {tracking.CHALLENGER_ALIAS} not moved.")
    return report


if __name__ == "__main__":
    main()

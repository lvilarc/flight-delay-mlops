"""The numbers the monitoring job computes on a window of production flights (D-014 to D-017).

Each function takes the flights of a window (from windows.py) and one of the served model's two
files (bundle.py): the drift reference of its training flights, or the evaluation on its test
period. They return plain dicts and floats; the job turns them into Prometheus metrics.

Drift (no label needed, on the drift window):
- feature_psi: PSI of each of the 10 drift features against the training flights, cut with the
  same bins (drift.py), on every flight received, whoever answered it;
- prediction_psi: PSI of the predicted classes against the model's own predicted shares on the
  test period, on the flights the model answered (the fallback's guesses are not the model's);
- unseen_share and null_share: flights with a value never seen in training, or with no value.
- fallback_share: flights answered by the fallback heuristic instead of the model.

Performance (on the performance window, flights with their label, answered by the model):
- performance: macro_f1, accuracy and precision/recall/f1 per class, with evaluate.py from
  training, so production and test numbers come from the same code (D-014);
- daily_performance: the same scores per flight date, for the trend;
- group_performance: macro_f1 per carrier and per origin airport with at least N flights in the
  window, next to that group's own macro_f1 on the test period (D-016). Smaller groups are left
  out: a few unusual flights would swing their score.
"""

from collections.abc import Mapping
from typing import Any

import pandas as pd

from src.monitoring import drift, windows
from src.training import evaluate

MIN_DAILY_LABELED_SHARE = 0.5   # a flight date gets its own scores from this share of labels on
MIN_GROUP_FLIGHTS = 200     # D-016: a subgroup is scored only with at least N flights in the window


def by_model(window: pd.DataFrame) -> pd.DataFrame:
    """The flights the model answered, not the fallback heuristic."""
    return window[window["source"] == "model"]


def feature_psi(window: pd.DataFrame, reference: Mapping[str, Any]) -> dict[str, float]:
    """PSI of each drift feature of the window against the training flights."""
    result = {}
    for feature, spec in reference["features"].items():
        current = drift.shares(drift.to_bins(window[feature], spec["binning"], spec["edges"]))
        result[feature] = drift.psi(spec["shares"], current)
    return result


def prediction_psi(window: pd.DataFrame, evaluation: Mapping[str, Any]) -> float:
    """PSI of the classes the model predicted in the window against its predicted shares on the test."""
    current = drift.shares(by_model(window)["prediction"].dropna().astype(str))
    return drift.psi(evaluation["predicted_shares"], current)


def unseen_share(window: pd.DataFrame, reference: Mapping[str, Any]) -> dict[str, float]:
    """Per categorical feature, the share of flights whose value never appeared in training.

    Flights with no value are not counted here but in null_share, so a new airport and a missing
    one stay two different alarms.
    """
    result = {}
    for feature, known in reference["known_values"].items():
        values = window[feature].dropna().astype(str)
        result[feature] = float((~values.isin(set(known))).sum() / len(window)) if len(window) else 0.0
    return result


def null_share(window: pd.DataFrame, features: list[str]) -> dict[str, float]:
    """Per feature, the share of flights that came without a value for it."""
    if not len(window):
        return dict.fromkeys(features, 0.0)
    return {feature: float(window[feature].isna().mean()) for feature in features}


def fallback_share(window: pd.DataFrame) -> float:
    """The share of flights answered by the fallback heuristic instead of the model (D-017: expected 0)."""
    return float((window["source"] == "fallback").mean()) if len(window) else 0.0


def scored(window: pd.DataFrame) -> pd.DataFrame:
    """The flights that can be scored: answered by the model and with their label."""
    model = by_model(window)
    return model[model["label"].notna()]


def performance(window: pd.DataFrame) -> dict[str, float]:
    """The D-014 metrics of the model on the window, and how many flights they come from.

    on_time_share is the share of flights that were on time: the accuracy of always answering
    on_time, which tells a bad model from a day with many delays.
    """
    flights = scored(window)
    if not len(flights):
        return {"flights": 0}
    metrics = evaluate.classification_metrics(flights["label"].astype(str), flights["prediction"].astype(str))
    return {"flights": len(flights), **metrics, "on_time_share": float((flights["label"] == "on_time").mean())}


def daily_performance(flights: pd.DataFrame) -> list[dict[str, Any]]:
    """The scores of each complete flight date, one entry per date and model version, oldest first.

    Every version in the logs is kept, not only the served one, so the history survives a promotion.
    A date is shown from half of its labels on, with labelled_share saying how many it has: the
    performance window is stricter (windows.py), but a date waiting for labels must not just vanish.
    """
    rows = by_model(flights[flights["FL_DATE"].isin(windows.labeled_dates(flights, MIN_DAILY_LABELED_SHARE))])
    result = []
    for (day, version), group in rows.groupby([rows["FL_DATE"], rows["model_version"].astype(str)]):
        if group["label"].notna().any():
            result.append({"date": day.isoformat(), "model_version": version, **performance(group),
                           "labelled_share": float(group["label"].notna().mean())})
    return result


def group_performance(window: pd.DataFrame, evaluation: Mapping[str, Any],
                      min_flights: int = MIN_GROUP_FLIGHTS) -> dict[str, dict[str, dict[str, float]]]:
    """Per subgroup column and value with at least `min_flights` scored flights: its flight count,
    macro_f1 in the window and macro_f1 on the test period (its own baseline, D-016).

    A value missing from the test evaluation (a carrier or airport new since then) has no baseline
    and is left out: there is nothing to compare it with.
    """
    flights = scored(window)
    result: dict[str, dict[str, dict[str, float]]] = {}
    for group, baselines in evaluation["subgroups"].items():
        result[group] = {}
        for value, rows in flights.groupby(flights[group].astype(str)):
            if len(rows) < min_flights or value not in baselines:
                continue
            metrics = evaluate.classification_metrics(rows["label"].astype(str), rows["prediction"].astype(str))
            result[group][str(value)] = {
                "flights": len(rows),
                "macro_f1": metrics["macro_f1"],
                "baseline_macro_f1": baselines[value]["macro_f1"],
            }
    return result

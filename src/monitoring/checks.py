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
"""

from collections.abc import Mapping
from typing import Any

import pandas as pd

from src.monitoring import drift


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

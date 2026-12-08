"""checks.py: the drift numbers of a window, against a reference built from hand-made flights."""

import pandas as pd
import pytest

from src.monitoring import checks, reference

TRAINING = pd.DataFrame({
    "CRS_DEP_TIME": [600 + 100 * (i % 12) for i in range(100)],
    "CRS_ARR_TIME": [800 + 100 * (i % 12) for i in range(100)],
    "CRS_ELAPSED_TIME": [60.0 + i for i in range(100)],
    "DISTANCE": [200.0 + 10 * i for i in range(100)],
    "OP_UNIQUE_CARRIER": ["AA", "DL", "UA", "WN"] * 25,
    "ORIGIN": ["JFK", "LAX"] * 50,
    "DEST": ["ORD", "ATL"] * 50,
    "ORIGIN_STATE_ABR": ["NY", "CA"] * 50,
    "DEST_STATE_ABR": ["IL", "GA"] * 50,
    "DAY_OF_WEEK": [1 + i % 7 for i in range(100)],
})
REFERENCE = reference.build_reference(TRAINING)
EVALUATION = {"predicted_shares": {"on_time": 0.8, "moderate_delay": 0.15, "severe_delay": 0.05}}


def window(flights=TRAINING, sources=None, predictions=None):
    """The flights as the job reads them from the logs, with who answered and what was predicted."""
    data = flights.copy()
    data["source"] = sources if sources is not None else "model"
    data["prediction"] = predictions if predictions is not None else (
        ["on_time"] * 80 + ["moderate_delay"] * 15 + ["severe_delay"] * 5)
    return data


def test_the_training_flights_themselves_show_no_drift():
    assert set(checks.feature_psi(window(), REFERENCE).values()) == {0.0}
    assert checks.prediction_psi(window(), EVALUATION) == pytest.approx(0.0)


def test_a_carrier_taking_over_raises_its_psi_only():
    shifted = TRAINING.copy()
    shifted["OP_UNIQUE_CARRIER"] = ["AA"] * 70 + ["DL", "UA", "WN"] * 10
    psi = checks.feature_psi(window(shifted), REFERENCE)
    assert psi["OP_UNIQUE_CARRIER"] > 0.25
    assert psi["ORIGIN"] == 0.0


def test_prediction_psi_ignores_the_fallback_answers():
    """Half the flights are fallback guesses of severe_delay: the model's own mix is unchanged."""
    data = pd.concat([window(), window(sources="fallback", predictions="severe_delay")])
    assert checks.prediction_psi(data, EVALUATION) == pytest.approx(0.0)
    assert checks.fallback_share(data) == 0.5


def test_a_model_that_stops_predicting_delays_drifts():
    assert checks.prediction_psi(window(predictions="on_time"), EVALUATION) > 0.25


def test_unseen_and_null_values_are_counted_apart():
    data = TRAINING.copy()
    data["ORIGIN"] = data["ORIGIN"].astype(object)
    data.loc[:9, "ORIGIN"] = "XYZ"             # 10 flights from an airport never seen in training
    data.loc[10:14, "ORIGIN"] = None           # 5 flights with no airport
    assert checks.unseen_share(window(data), REFERENCE)["ORIGIN"] == 0.10
    assert checks.unseen_share(window(data), REFERENCE)["DEST"] == 0.0
    assert checks.null_share(window(data), ["ORIGIN", "DEST"]) == {"ORIGIN": 0.05, "DEST": 0.0}


def test_an_empty_window_gives_zeros_not_errors():
    empty = window().iloc[0:0]
    assert checks.fallback_share(empty) == 0.0
    assert set(checks.unseen_share(empty, REFERENCE).values()) == {0.0}
    assert checks.null_share(empty, ["ORIGIN"]) == {"ORIGIN": 0.0}

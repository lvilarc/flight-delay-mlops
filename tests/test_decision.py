"""The decision rule (src/training/decision.py) and the expected_cost metric (D-011)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("sklearn")  # only installed with the train group

from src.training import decision, evaluate
from src.training.labels import CLASSES

TRAIN = yaml.safe_load((Path(__file__).parents[1] / "configs" / "train.yaml").read_text())
COST = [[0, 1, 2], [3, 0, 1], [4, 1, 0]]
ZERO_ONE = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]


class FittedStub:
    """A fitted model reduced to what DecisionClassifier reads: classes_ in sklearn's alphabetical order."""

    classes_ = np.array(sorted(CLASSES))    # moderate_delay, on_time, severe_delay


def probabilities(on_time, moderate, severe):
    """One row of probabilities in the stub's column order (alphabetical, not CLASSES order)."""
    return np.array([[moderate, on_time, severe]])


def decide(rule, cost, proba):
    """The class the rule picks for one row of probabilities."""
    return decision.DecisionClassifier(FittedStub(), rule, cost).decide(proba)[0]


def test_config_decision_is_valid():
    """The decision block in configs/train.yaml passes the same check as a training run."""
    decision.check(TRAIN["decision"])


def test_min_cost_needs_evidence_before_alerting():
    """60% moderate_delay is the most probable class, but a false alarm costs 3, so on_time is cheaper."""
    proba = probabilities(on_time=0.4, moderate=0.6, severe=0.0)
    assert decide("argmax", COST, proba) == "moderate_delay"
    assert decide("min_cost", COST, proba) == "on_time"     # costs: on_time 0.6, moderate 1.2, severe 2.2


def test_min_cost_alerts_when_the_delay_is_likely():
    """With 70% severe_delay the alert is worth its risk."""
    proba = probabilities(on_time=0.1, moderate=0.2, severe=0.7)
    assert decide("min_cost", COST, proba) == "severe_delay"  # costs: on_time 1.6, moderate 1.0, severe 0.6


def test_min_cost_with_zero_one_cost_is_argmax():
    """Every mistake costing 1 makes the cheapest class the most probable one."""
    rng = np.random.default_rng(0)
    proba = rng.dirichlet([1, 1, 1], size=200)
    model = decision.DecisionClassifier(FittedStub(), "min_cost", ZERO_ONE)
    assert list(model.decide(proba)) == list(FittedStub.classes_[np.argmax(proba, axis=1)])


@pytest.mark.parametrize(("change", "message"), [
    ({"rule": "threshold"}, "expected one of"),
    ({"cost": [[0, 1], [1, 0]]}, "3x3"),
    ({"cost": [[0, 1, 2], [3, 0, 1], [4, 1]]}, "3x3"),
    ({"cost": [[0, 1, 2], [3, 0, -1], [4, 1, 0]]}, "negative"),
    ({"cost": [[1, 1, 2], [3, 0, 1], [4, 1, 0]]}, "diagonal"),
])
def test_bad_decision_is_rejected(change, message):
    """An unknown rule or a malformed cost matrix fails before training."""
    with pytest.raises(ValueError, match=message):
        decision.check({"rule": "min_cost", "cost": COST, **change})


def test_expected_cost_weights_each_mistake():
    """Always predicting on_time on one flight of each class costs (0 + 1 + 2) / 3."""
    y_true = CLASSES
    y_pred = ["on_time"] * 3
    assert evaluate.expected_cost(evaluate.confusion(y_true, y_pred), COST) == pytest.approx(1.0)


def test_expected_cost_reads_the_matrix_as_predicted_by_true():
    """A false severe alert (predicted severe, true on_time) costs cost[2][0] = 4, not cost[0][2] = 2."""
    matrix = evaluate.confusion(["on_time"], ["severe_delay"])
    assert evaluate.expected_cost(matrix, COST) == pytest.approx(4.0)

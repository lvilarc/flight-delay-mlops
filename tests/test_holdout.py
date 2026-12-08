"""holdout.py: the report of a model on the test period, on a tiny hand-made sample."""

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.training import holdout, tracking
from src.training.decision import DecisionClassifier
from src.training.labels import CLASSES

COST = [[0, 1, 2], [3, 0, 1], [4, 1, 0]]


def flights():
    """Six test flights of two carriers: short ones on time, long ones late."""
    return pd.DataFrame({
        "DISTANCE": [100.0, 150.0, 500.0, 550.0, 900.0, 950.0],
        "OP_UNIQUE_CARRIER": pd.Categorical(["AA", "DL", "AA", "DL", "AA", "DL"]),
        "ORIGIN": pd.Categorical(["JFK", "JFK", "LAX", "LAX", "LAX", "ORD"]),
        "target": pd.Categorical(
            ["on_time", "on_time", "moderate_delay", "moderate_delay", "severe_delay", "severe_delay"],
            categories=CLASSES,
        ),
    })


def fitted(rule="argmax"):
    """A real DecisionClassifier, as registered by train.py, fitted on the same six flights."""
    data = flights()
    model = DecisionClassifier(LogisticRegression(C=100.0), rule=rule, cost=COST)
    return model.fit(data[["DISTANCE"]], data["target"].astype(str))


CONFIG = {"features": ["DISTANCE"], "decision": {"rule": "argmax", "cost": COST}}
GROUPS = ["OP_UNIQUE_CARRIER", "ORIGIN"]


def test_monitoring_groups_come_from_allowed_columns():
    assert holdout.monitoring_groups() == ["OP_UNIQUE_CARRIER", "ORIGIN"]


def test_report_has_every_d006_metric_and_the_extras():
    report = holdout.evaluate_model(fitted(), CONFIG, flights(), GROUPS)
    assert report["flights"] == 6
    assert set(tracking.REQUIRED_METRICS) <= set(report["metrics"])
    assert set(report["subgroups"]) == set(GROUPS)
    assert sum(map(sum, report["confusion"])) == 6
    assert set(report["predicted_shares"]) == set(CLASSES)


def test_a_model_that_separates_the_classes_scores_one():
    report = holdout.evaluate_model(fitted(), CONFIG, flights(), GROUPS)
    assert report["metrics"]["macro_f1"] == 1.0
    assert report["metrics"]["expected_cost"] == 0.0
    assert report["predicted_shares"] == report["true_shares"]
    assert report["subgroups"]["OP_UNIQUE_CARRIER"]["AA"] == {"flights": 3, "macro_f1": 1.0}


def test_predictions_follow_the_model_decision_rule():
    """With false alarms costing 3 to 4, the same probabilities give more on_time predictions."""
    argmax = holdout.evaluate_model(fitted("argmax"), CONFIG, flights(), GROUPS)
    min_cost = holdout.evaluate_model(fitted("min_cost"), CONFIG, flights(), GROUPS)
    assert min_cost["predicted_shares"]["on_time"] >= argmax["predicted_shares"]["on_time"]


def test_class_shares_list_every_class_even_if_never_predicted():
    assert holdout.class_shares(["on_time", "on_time", "severe_delay", "on_time"]) == {
        "on_time": 0.75, "moderate_delay": 0.0, "severe_delay": 0.25,
    }


def test_group_scores_count_the_flights_of_each_value():
    data = flights()
    scores = holdout.group_scores(data["target"], data["target"], data["ORIGIN"])
    assert {value: score["flights"] for value, score in scores.items()} == {"JFK": 2, "LAX": 3, "ORD": 1}


def test_a_class_missing_from_a_group_scores_zero_like_in_training():
    """ORD has one severe_delay flight: even right, the two absent classes count as 0 in its
    macro_f1 (evaluate.py averages the three classes). Test period and production use the same
    rule, so a group is still compared like with like."""
    data = flights()
    scores = holdout.group_scores(data["target"], data["target"], data["ORIGIN"])
    assert scores["ORD"]["macro_f1"] == pytest.approx(1 / 3)


def test_version_or_alias_is_required():
    """The command needs to know which version to score."""
    with pytest.raises(SystemExit):
        holdout.parse_args([])
    assert holdout.parse_args(["--alias", "challenger"]).alias == "challenger"


def test_challenger_is_only_moved_when_asked():
    """Scoring alone moves no alias; --challenger (the Holdout workflow) marks the version tested."""
    assert holdout.parse_args(["--version", "9"]).challenger is False
    assert holdout.parse_args(["--version", "9", "--challenger"]).challenger is True

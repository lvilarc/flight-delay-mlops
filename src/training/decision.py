"""How a model turns its class probabilities into one predicted class (D-011).

The rule is chosen by the `decision` block in configs/train.yaml:
- min_cost: Bayes decision. Predict the class with the lowest expected cost, given the model's
  probabilities and the cost matrix. With our matrix a false delay alert costs more than a missed
  delay, so the model needs real evidence before it predicts a delay.
- argmax: the most probable class, as sklearn's predict does. Kept to compare with the runs
  before D-011. It is the same as min_cost with a 0-1 cost (1 for every mistake).

The cost matrix is in CLASSES order, rows = predicted class, columns = true class.
The model is saved with its rule (DecisionClassifier), so the API decides exactly as training did.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from src.training.labels import CLASSES

RULES = ("min_cost", "argmax")
TRUSTED_TYPE = "src.training.decision.DecisionClassifier"   # for MLflow's skops loader


def check(decision: Mapping[str, Any]) -> None:
    """Fail early on an unknown rule or a cost matrix that is not 3x3, non-negative, with zeros on the diagonal."""
    if decision["rule"] not in RULES:
        raise ValueError(f"decision.rule: {decision['rule']!r}, expected one of {list(RULES)}")
    try:
        cost = np.asarray(decision["cost"], dtype=float)
    except (TypeError, ValueError) as e:
        raise ValueError(f"decision.cost must be a {len(CLASSES)}x{len(CLASSES)} matrix of numbers") from e
    if cost.shape != (len(CLASSES), len(CLASSES)):
        raise ValueError(f"decision.cost must be {len(CLASSES)}x{len(CLASSES)} (rows predicted, "
                         f"columns true, in the order {CLASSES}), got shape {cost.shape}")
    if (cost < 0).any():
        raise ValueError("decision.cost has a negative cost")
    if np.diag(cost).any():
        raise ValueError("decision.cost must be 0 on the diagonal: a right prediction costs nothing")


class DecisionClassifier(BaseEstimator, ClassifierMixin):
    """A classifier (the preprocessing + model pipeline) and the rule that picks its predicted class.

    fit and predict_proba go to the wrapped estimator unchanged; only predict applies the rule.
    """

    def __init__(self, estimator: Any, rule: str = "min_cost", cost: Any = None):
        """Store the params as given (sklearn convention); check() validates them before training."""
        self.estimator = estimator
        self.rule = rule
        self.cost = cost

    @property
    def classes_(self) -> np.ndarray:
        """The classes in the order of predict_proba's columns (sklearn sorts them alphabetically)."""
        return self.estimator.classes_

    def fit(self, X: Any, y: Any, **fit_params: Any) -> "DecisionClassifier":
        """Fit the wrapped estimator; fit_params go to it unchanged (e.g. model__categorical_feature)."""
        self.estimator.fit(X, y, **fit_params)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Probability of each class for each row, columns in classes_ order."""
        return self.estimator.predict_proba(X)

    def predict(self, X: Any) -> np.ndarray:
        """The class the rule picks for each row."""
        return self.decide(self.predict_proba(X))

    def decide(self, proba: np.ndarray) -> np.ndarray:
        """The class the rule picks for each row of probabilities (columns in classes_ order).

        Separate from predict so training can score the probabilities and the decisions from one
        predict_proba call.
        """
        if self.rule == "argmax":
            return self.classes_[np.argmax(proba, axis=1)]
        expected_cost = proba @ self._cost_in_classes_order().T     # rows: flights, columns: predicted class
        return self.classes_[np.argmin(expected_cost, axis=1)]

    def _cost_in_classes_order(self) -> np.ndarray:
        """The cost matrix with rows and columns reordered from CLASSES to classes_."""
        order = [CLASSES.index(c) for c in self.classes_]
        return np.asarray(self.cost, dtype=float)[np.ix_(order, order)]

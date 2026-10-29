"""Metrics for a trained model, as plain Python values (no MLflow here; tracking.py logs them).

Names follow D-006: macro_f1, accuracy, and precision/recall/f1 per class; and D-011:
expected_cost (the cost of the decisions) and log_loss (how good the probabilities are).
"""

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)

from src.training.labels import CLASSES


def classification_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """macro_f1, accuracy and precision_/recall_/f1_<class> for the three classes."""
    # zero_division=0: a class never predicted scores 0 instead of warning. sklearn has no type stubs,
    # so pyright guesses `str` from its default "warn"; 0 is valid.
    scores = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, zero_division=0  # pyright: ignore[reportArgumentType]
    )
    precision, recall, f1 = (np.asarray(s) for s in scores[:3])
    macro_f1 = f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)  # pyright: ignore[reportArgumentType]
    metrics = {
        "macro_f1": float(macro_f1),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    for i, cls in enumerate(CLASSES):
        metrics[f"precision_{cls}"] = float(precision[i])
        metrics[f"recall_{cls}"] = float(recall[i])
        metrics[f"f1_{cls}"] = float(f1[i])
    return metrics


def decision_metrics(y_true: Any, y_pred: Any, proba: Any, classes: Any, cost: Any) -> dict[str, float]:
    """expected_cost of the predictions under the cost matrix, and log_loss of the probabilities.

    `proba` columns follow `classes` (the model's classes_); `cost` is in CLASSES order, rows =
    predicted, columns = true (configs/train.yaml, decision.cost).
    """
    return {
        "expected_cost": expected_cost(confusion(y_true, y_pred), cost),
        "log_loss": float(log_loss(y_true, proba, labels=list(classes))),
    }


def expected_cost(matrix: Any, cost: Any) -> float:
    """Average cost per flight: each cell of the confusion matrix times its cost, over the number of flights.

    The confusion matrix has rows = true, columns = predicted; the cost matrix the other way round.
    """
    counts = np.asarray(matrix, dtype=float)
    return float((counts * np.asarray(cost, dtype=float).T).sum() / counts.sum())


def confusion(y_true: Any, y_pred: Any) -> list[list[int]]:
    """Confusion matrix with rows = true class and columns = predicted class, in CLASSES order."""
    return confusion_matrix(y_true, y_pred, labels=CLASSES).tolist()


def mean_over_folds(fold_metrics: list[dict[str, float]]) -> dict[str, float]:
    """Each metric averaged over the folds, plus macro_f1_std and expected_cost_std (how much the folds disagree).

    The mean keeps the same names, so a cross-validated run compares with a calendar run on the
    same columns in MLflow.
    """
    means = {name: float(np.mean([m[name] for m in fold_metrics])) for name in fold_metrics[0]}
    spreads = {f"{name}_std": float(np.std([m[name] for m in fold_metrics]))
               for name in ("macro_f1", "expected_cost")}
    return {**means, **spreads}


def sum_confusions(matrices: list[list[list[int]]]) -> list[list[int]]:
    """The fold confusion matrices added up: every validation flight of every fold, once."""
    return np.sum(matrices, axis=0).tolist()

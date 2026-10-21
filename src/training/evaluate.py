"""Metrics for a trained model, as plain Python values (no MLflow here; tracking.py logs them).

Names follow D-006: macro_f1 (main metric), accuracy, and precision/recall/f1 per class.
"""

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.training.dataset import CLASSES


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


def confusion(y_true: Any, y_pred: Any) -> list[list[int]]:
    """Confusion matrix with rows = true class and columns = predicted class, in CLASSES order."""
    return confusion_matrix(y_true, y_pred, labels=CLASSES).tolist()

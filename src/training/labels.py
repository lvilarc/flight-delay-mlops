"""The target: the three delay classes and the minute thresholds between them.

Defined once here and imported everywhere (data loading, metrics, MLflow logging), so the label
names can't drift apart. The thresholds match `target.classes` in configs/allowed_columns.yaml;
tests/test_labels.py fails if the two disagree.
"""

from typing import cast

import pandas as pd

CLASSES = ["on_time", "moderate_delay", "severe_delay"]
MODERATE_FROM = 15      # minutes of arrival delay: 15 <= ARR_DELAY < 60 is moderate_delay
SEVERE_FROM = 60        # minutes of arrival delay: ARR_DELAY >= 60 is severe_delay


def delay_class(arr_delay: pd.Series) -> pd.Series:
    """Turn arrival delay minutes into the three classes (an ordered category with CLASSES as labels)."""
    classes = pd.cut(
        arr_delay, [-float("inf"), MODERATE_FROM, SEVERE_FROM, float("inf")], right=False, labels=CLASSES
    )
    return cast(pd.Series, classes)     # pd.cut on a Series returns a Series; its type hints can't tell

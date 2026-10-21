"""Logistic regression: the baseline. A simple linear model to measure the other models against."""

from sklearn.linear_model import LogisticRegression

from src.training.models.base import ModelSpec
from src.training.models.preprocessing import linear_preprocessing

SPEC = ModelSpec(
    estimator=LogisticRegression,
    preprocessing=linear_preprocessing,
    skops_trusted_types=("numpy.dtype",),           # stored by the one-hot and bucket encoders
)

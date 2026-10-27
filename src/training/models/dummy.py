"""Dummy baseline: ignores the features, so its scores are the floor every real model must beat.

Strategies (models.dummy.strategy in configs/train.yaml):
- most_frequent: always predicts the most common class in training (on_time).
- stratified: guesses at random with the class mix of the training labels (seeded by `seed`).

It learns only from the training labels, like any other model, so it never sees the
class mix of validation or test. It takes the raw columns with no preprocessing, since it
never looks at them.
"""

from sklearn.dummy import DummyClassifier

from src.training.models.base import ModelSpec

SPEC = ModelSpec(estimator=DummyClassifier)

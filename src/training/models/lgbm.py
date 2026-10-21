"""LightGBM: gradient-boosted decision trees."""

from lightgbm import LGBMClassifier

from src.training.models.base import ModelSpec
from src.training.models.preprocessing import tree_preprocessing

SPEC = ModelSpec(
    estimator=LGBMClassifier,
    preprocessing=tree_preprocessing,
    skops_trusted_types=(
        "collections.OrderedDict",
        "lightgbm.basic.Booster",
        "lightgbm.sklearn.LGBMClassifier",
    ),
)

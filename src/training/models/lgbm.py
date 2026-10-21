"""LightGBM: gradient-boosted decision trees."""

from typing import Any

from lightgbm import LGBMClassifier

from src.training.models.base import ModelSpec
from src.training.models.preprocessing import (
    tree_categorical_positions,
    tree_preprocessing,
)


def lgbm_fit_params(groups: dict[str, list[str]]) -> dict[str, Any]:
    """Tell LightGBM which columns are categories, so it splits on groups of them.

    With this a split can be "ORIGIN in {ORD, EWR, SFO, ...}"; without it LightGBM reads the
    integer codes as numbers and can only split on alphabetical ranges like "ORIGIN <= JFK".
    """
    return {"categorical_feature": tree_categorical_positions(groups)}


SPEC = ModelSpec(
    estimator=LGBMClassifier,
    preprocessing=tree_preprocessing,
    skops_trusted_types=(
        "collections.OrderedDict",
        "lightgbm.basic.Booster",
        "lightgbm.sklearn.LGBMClassifier",
    ),
    fit_params=lgbm_fit_params,
)

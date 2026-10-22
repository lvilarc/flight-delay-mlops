"""What every model file provides (ModelSpec) and what the training code needs from a model (Classifier)."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from sklearn.compose import ColumnTransformer


class Classifier(Protocol):
    """What the training code needs from a model: the scikit-learn classifier API.

    A Protocol, not a base class, so any model that has these methods fits (sklearn, LightGBM, ...)
    without having to inherit from anything.
    """

    def fit(self, X: Any, y: Any) -> Any:
        """Train on features X and labels y."""
        ...

    def predict(self, X: Any) -> Any:
        """Predicted class for each row of X."""
        ...

    def predict_proba(self, X: Any) -> Any:
        """Probability of each class for each row of X."""
        ...

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """The model's constructor parameters (used to check the config and log the params)."""
        ...


@dataclass(frozen=True)
class ModelSpec:
    """Everything specific to one model, declared once in its own file (e.g. models/lgbm.py).

    - estimator: the model class; the config block's params are passed to it unchanged.
    - preprocessing: builds the input transformation from the grouped features. None means the
      model takes the raw columns unchanged (e.g. the dummy, which ignores them).
    - skops_trusted_types: extra types MLflow must trust to load the saved model (skops format).
      If one is missing, tests/test_train.py fails and names it.
    - fit_params: settings passed to the model's fit() that depend on the features, e.g. which
      columns are categories. Set by the code, not the config, since they follow from `features`.
    """

    estimator: Callable[..., Classifier]
    preprocessing: Callable[[dict[str, list[str]]], ColumnTransformer] | None = None
    skops_trusted_types: tuple[str, ...] = ()
    fit_params: Callable[[dict[str, list[str]]], dict[str, Any]] | None = None

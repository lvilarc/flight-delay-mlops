"""The models a training config can pick, by short name. One file per model.

Convention (configs/train.yaml):
- `model` names the block to train; it must be a key in MODELS and in `models`.
- Each block under `models` holds only that model's own params, under the scikit-learn API names,
  passed to the class unchanged. Shared settings (`features`, `seed`) stay outside the blocks.

Adding a model, e.g. a random forest:
1. Create models/rf.py with a SPEC = ModelSpec(...) (copy logreg.py or lgbm.py as a start).
2. Add "rf": rf.SPEC to MODELS below.
3. Add an `rf:` block under `models` in configs/train.yaml.
4. Run the tests: they check the params and that the saved model loads.

The saved pipeline (preprocessing + model) takes the raw BTS columns, as the API receives them.
"""

from typing import Any

from sklearn.pipeline import Pipeline

from src.training import features
from src.training.models import dummy, lgbm, logreg
from src.training.models.base import Classifier, ModelSpec

MODELS: dict[str, ModelSpec] = {
    "dummy": dummy.SPEC,     # floor: ignores the features
    "logreg": logreg.SPEC,   # simplest real model
    "lgbm": lgbm.SPEC,
}


def get_spec(name: str) -> ModelSpec:
    """The ModelSpec for a model name, or an error listing the valid names."""
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}, expected one of {sorted(MODELS)}")
    return MODELS[name]


def build_model(name: str, params: dict[str, Any], seed: int) -> Classifier:
    """Create the model chosen in the config, with its params and the shared seed as random_state.

    The params are checked here, right before use, so values from the file and from run-time
    overrides (terminal, GitHub) go through the same check. Without it a typo like `num_leave`
    would be accepted silently by LightGBM and ignored.
    """
    estimator = get_spec(name).estimator
    if "random_state" in params:
        raise ValueError(f"{name}: set random_state via the top-level `seed`, not in the model block")

    valid = set(estimator().get_params())
    unknown = sorted(set(params) - valid)
    if unknown:
        raise ValueError(f"{name}: not parameters of the model: {unknown}. Valid: {sorted(valid)}")

    return estimator(**params, random_state=seed)


def build_pipeline(name: str, params: dict[str, Any], seed: int, groups: dict[str, list[str]],
                   derived: dict[str, Any] | None = None) -> Pipeline:
    """Preprocessing + model in one pipeline, so training and serving transform the inputs the same way.

    `groups` are the features grouped as in allowed_features (see dataset.feature_groups).
    A model without preprocessing gets "passthrough": the raw columns reach it unchanged, and the
    pipeline keeps the same two steps for every model.

    `derived` is the `derived` block of configs/train.yaml (D-018). With blocks, a first step adds
    their columns (and drops FL_DATE); they are numeric, so the preprocessing gets them as numbers.
    """
    model = build_model(name, params, seed)    # checks the name and params first
    blocks = list(derived["blocks"]) if derived else []
    if blocks:
        groups = {**groups, "numeric": [*groups["numeric"], *features.output_columns(blocks)]}
    preprocessing = get_spec(name).preprocessing
    preprocess = "passthrough" if preprocessing is None else preprocessing(groups)
    steps: list[tuple[str, Any]] = [("preprocess", preprocess), ("model", model)]
    if blocks:
        step = features.DerivedFeatures(blocks, smoothing=derived["smoothing"], min_flights=derived["min_flights"])
        steps.insert(0, ("derived", step))
    return Pipeline(steps)


def fit_params(name: str, groups: dict[str, list[str]]) -> dict[str, Any]:
    """The model's fit() settings that depend on the features, named for the pipeline's fit().

    Pipeline.fit passes `model__<key>` to the step named "model", so {"categorical_feature": [...]}
    becomes {"model__categorical_feature": [...]}. Empty for models that need none.
    """
    spec_fit_params = get_spec(name).fit_params
    if spec_fit_params is None:
        return {}
    return {f"model__{key}": value for key, value in spec_fit_params(groups).items()}

"""The model blocks in configs/train.yaml must match src/training/models/, and build_model checks its params."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("lightgbm")  # only installed with the train group

from src.training.models import MODELS, build_model, build_pipeline, fit_params

TRAIN = yaml.safe_load((Path(__file__).parents[1] / "configs" / "train.yaml").read_text())


def test_every_block_has_a_model_class():
    """Each block under `models` must be a model the code can build."""
    unknown = sorted(set(TRAIN["models"]) - set(MODELS))
    assert not unknown, f"blocks in configs/train.yaml with no entry in MODELS: {unknown}"


@pytest.mark.parametrize("name", sorted(TRAIN["models"]))
def test_every_block_builds(name):
    """Each block in the file passes build_model's checks, and its params and the seed reach the model."""
    model = build_model(name, TRAIN["models"][name], seed=TRAIN["seed"])
    assert type(model) is MODELS[name].estimator
    params = model.get_params()
    assert params["random_state"] == TRAIN["seed"]
    for key, value in TRAIN["models"][name].items():
        assert params[key] == value


def test_dummy_most_frequent_learns_the_majority_from_training_labels():
    """The floor model predicts the most common training class for every row, whatever the features."""
    X = pd.DataFrame({"DISTANCE": [1.0, 2.0, 3.0, 4.0]})
    y = ["moderate_delay", "moderate_delay", "moderate_delay", "on_time"]
    model = build_model("dummy", {"strategy": "most_frequent"}, seed=0).fit(X, y)
    assert list(model.predict(X)) == ["moderate_delay"] * 4


def test_unknown_param_is_rejected():
    """A typo like `num_leave` fails instead of being silently ignored by LightGBM."""
    with pytest.raises(ValueError, match="num_leave"):
        build_model("lgbm", {"num_leave": 31}, seed=0)


def test_random_state_in_block_is_rejected():
    """random_state comes from the top-level `seed`, never from a model block."""
    with pytest.raises(ValueError, match="seed"):
        build_model("logreg", {"random_state": 7}, seed=0)


def test_unknown_model_name_is_rejected():
    """A name that is not in MODELS fails with the list of valid names."""
    with pytest.raises(ValueError, match="logreg"):
        build_model("lightgbm", {}, seed=0)


def test_lgbm_treats_categories_as_categories():
    """LightGBM splits on groups of airports, not on alphabetical ranges of their codes.

    Every third airport is "bad", so the bad ones are scattered through the alphabet: only
    category splits can separate them in a few trees.
    """
    groups = {"numeric": ["DISTANCE"], "categorical": ["ORIGIN"], "calendar": []}
    rng = np.random.default_rng(0)
    airports = [f"A{i:02d}" for i in range(40)]
    X = pd.DataFrame({"ORIGIN": pd.Categorical(rng.choice(airports, 3000)), "DISTANCE": rng.uniform(100, 2000, 3000)})
    y = np.where(X["ORIGIN"].isin(airports[::3]), "severe_delay", "on_time")

    pipeline = build_pipeline("lgbm", {"n_estimators": 5, "num_leaves": 4}, seed=0, groups=groups)
    pipeline.fit(X, y, **fit_params("lgbm", groups))

    origin_info = pipeline.named_steps["model"].booster_.dump_model()["feature_infos"]["Column_0"]
    assert "values" in origin_info, "ORIGIN was treated as a number, not a category"
    assert (pipeline.predict(X) == y).mean() == 1.0


def test_models_without_fit_params_get_none():
    """Models that need no fit-time settings get an empty dict."""
    assert fit_params("logreg", {"numeric": [], "categorical": ["ORIGIN"], "calendar": []}) == {}


def test_model_without_preprocessing_gets_the_raw_columns():
    """The dummy declares no preprocessing, so its pipeline passes the raw columns straight through."""
    groups = {"numeric": ["DISTANCE"], "categorical": ["ORIGIN"], "calendar": []}
    pipeline = build_pipeline("dummy", {"strategy": "most_frequent"}, seed=0, groups=groups)
    assert pipeline.named_steps["preprocess"] == "passthrough"

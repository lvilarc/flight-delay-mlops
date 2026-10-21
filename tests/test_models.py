"""The model blocks in configs/train.yaml must match src/training/models.py, and build_model checks its params."""

from pathlib import Path

import pytest
import yaml

pytest.importorskip("lightgbm")  # only installed with the train group

from src.training.models import MODELS, build_model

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

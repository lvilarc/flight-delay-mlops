"""Contract test: the features in configs/train.yaml must be allowed by configs/allowed_columns.yaml.

The yaml is the single source of truth for which columns a model may use (D-002).
These tests fail in CI if a training config picks a column that is not allowed, or a forbidden one.
"""

from collections import Counter
from pathlib import Path

import yaml

CONFIGS = Path(__file__).parents[1] / "configs"
COLUMNS = yaml.safe_load((CONFIGS / "allowed_columns.yaml").read_text())
TRAIN = yaml.safe_load((CONFIGS / "train.yaml").read_text())

ALLOWED = {col for group in COLUMNS["allowed_features"].values() for col in group}
FORBIDDEN = set(COLUMNS["forbidden"])
FEATURES = TRAIN["features"]


def test_features_are_not_empty():
    """The config must pick at least one feature."""
    assert FEATURES, "configs/train.yaml has no features"


def test_features_are_allowed():
    """Every feature must be listed in allowed_features (not available_not_used, not unknown)."""
    not_allowed = sorted(set(FEATURES) - ALLOWED)
    assert not not_allowed, f"features not in allowed_features: {not_allowed}"


def test_no_forbidden_features():
    """No feature may be a forbidden (post-departure or label-derived) column."""
    forbidden = sorted(set(FEATURES) & FORBIDDEN)
    assert not forbidden, f"forbidden columns used as features: {forbidden}"


def test_label_is_never_a_feature():
    """ARR_DELAY is the label source, so it can never be an input."""
    assert COLUMNS["target"]["source_column"] not in FEATURES


def test_selected_model_has_a_block():
    """`model` must name one of the blocks under `models`."""
    assert TRAIN["model"] in TRAIN["models"], (
        f"model: {TRAIN['model']!r} has no block under models (blocks: {sorted(TRAIN['models'])})"
    )


def test_training_cutoff_is_pinned_to_the_approved_data_end():
    assert TRAIN["split"]["data_end"] == "2023-12-31"


def test_features_are_not_duplicated():
    """Each feature is listed once."""
    duplicates = sorted(col for col, n in Counter(FEATURES).items() if n > 1)
    assert not duplicates, f"features listed more than once: {duplicates}"

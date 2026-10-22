"""The delay thresholds in src/training/labels.py must match configs/allowed_columns.yaml."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.training.labels import CLASSES, delay_class

COLUMNS = yaml.safe_load((Path(__file__).parents[1] / "configs" / "allowed_columns.yaml").read_text())
RULES = COLUMNS["target"]["classes"]   # e.g. moderate_delay: "15 <= ARR_DELAY < 60"


def test_class_names_match_the_yaml():
    """Same three classes, in the same order."""
    assert list(RULES) == CLASSES


@pytest.mark.parametrize("minutes", [-30.0, 0.0, 14.9, 15.0, 59.9, 60.0, 61.0, 300.0])
def test_thresholds_match_the_yaml(minutes):
    """Each delay, including the exact boundaries, lands in the class whose yaml rule it satisfies.

    The rules are plain comparisons like "15 <= ARR_DELAY < 60", so they can be evaluated directly.
    """
    expected = [cls for cls, rule in RULES.items() if eval(rule, {}, {"ARR_DELAY": minutes})]
    assert len(expected) == 1, f"{minutes} min matches {expected} in the yaml"
    assert delay_class(pd.Series([minutes]))[0] == expected[0]

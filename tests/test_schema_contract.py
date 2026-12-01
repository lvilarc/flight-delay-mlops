"""Contract test: the API schema must match configs/allowed_columns.yaml.

The yaml is the single source of truth for which columns a model may use (D-002).
These tests fail in CI if the API schema and the yaml drift apart.
"""

from pathlib import Path

import yaml

from src.api.schemas import FlightInstance

CONFIG = yaml.safe_load((Path(__file__).parents[1] / "configs" / "allowed_columns.yaml").read_text())

ALLOWED = {col for group in CONFIG["allowed_features"].values() for col in group}
NOT_USED = set(CONFIG["available_not_used"])
FORBIDDEN = set(CONFIG["forbidden"])
SPLIT_KEY = CONFIG["roles"]["split_key"]  # FL_DATE: accepted by the API to derive calendar features
SCHEMA_FIELDS = set(FlightInstance.model_fields)


def test_schema_fields_match_allowed_features():
    expected = ALLOWED | {SPLIT_KEY}
    assert SCHEMA_FIELDS == expected, (
        f"missing in schema: {sorted(expected - SCHEMA_FIELDS)}, "
        f"not allowed in yaml: {sorted(SCHEMA_FIELDS - expected)}"
    )


def test_schema_has_no_forbidden_columns():
    assert not SCHEMA_FIELDS & FORBIDDEN, f"forbidden columns in schema: {sorted(SCHEMA_FIELDS & FORBIDDEN)}"


def test_history_only_columns_stay_forbidden_inputs():
    """D-018: a history-only column is averaged over past days, so it must stay forbidden and out of the API."""
    history_only = set(CONFIG["roles"]["history_only"])
    assert history_only <= FORBIDDEN, f"history_only but not forbidden: {sorted(history_only - FORBIDDEN)}"
    assert not history_only & SCHEMA_FIELDS


def test_label_is_never_an_input():
    assert CONFIG["target"]["source_column"] not in SCHEMA_FIELDS


def test_yaml_sections_do_not_overlap():
    pairs = {
        "allowed_features & available_not_used": ALLOWED & NOT_USED,
        "allowed_features & forbidden": ALLOWED & FORBIDDEN,
        "available_not_used & forbidden": NOT_USED & FORBIDDEN,
    }
    overlaps = {name: sorted(cols) for name, cols in pairs.items() if cols}
    assert not overlaps, f"columns listed in more than one section: {overlaps}"

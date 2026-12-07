"""reference.py: the training period it uses and the content of the reference."""

import json

import pandas as pd
import yaml

from src.monitoring import drift, reference


def flights(n=100):
    """A small training sample with every drift feature."""
    return pd.DataFrame({
        "CRS_DEP_TIME": [600 + 100 * (i % 12) for i in range(n)],
        "CRS_ARR_TIME": [800 + 100 * (i % 12) for i in range(n)],
        "CRS_ELAPSED_TIME": [60.0 + i for i in range(n)],
        "DISTANCE": [200.0 + 10 * i for i in range(n)],
        "OP_UNIQUE_CARRIER": ["AA", "DL", "UA", "WN"] * (n // 4),
        "ORIGIN": ["JFK", "LAX"] * (n // 2),
        "DEST": ["ORD", "ATL"] * (n // 2),
        "ORIGIN_STATE_ABR": ["NY", "CA"] * (n // 2),
        "DEST_STATE_ABR": ["IL", "GA"] * (n // 2),
        "DAY_OF_WEEK": [1 + i % 7 for i in range(n)],
    })


def test_training_period_is_the_one_train_py_uses(tmp_path):
    """With 2022-2023 on disk and configs/train.yaml, the registered model trains up to 2023-09-12."""
    for month in pd.period_range("2022-01", "2023-12", freq="M"):
        (tmp_path / f"ontime_{month.year}_{month.month:02d}.csv").touch()
    config = yaml.safe_load(reference.DEFAULT_CONFIG.read_text())
    start, end = reference.training_period(config, raw_dir=tmp_path)
    assert (str(start), str(end)) == ("2022-01-01", "2023-09-12")


def test_reference_has_every_drift_feature_with_shares_summing_to_one():
    ref = reference.build_reference(flights())
    assert ref["flights"] == 100
    assert set(ref["features"]) == set(drift.BINNING)
    for feature in ref["features"].values():
        assert abs(sum(feature["shares"].values()) - 1) < 1e-9


def test_only_decile_features_keep_edges():
    ref = reference.build_reference(flights())
    for name, feature in ref["features"].items():
        assert (feature["edges"] is not None) == (drift.BINNING[name] == "decile")


def test_known_values_list_each_categorical_value_once():
    ref = reference.build_reference(flights())
    assert ref["known_values"]["OP_UNIQUE_CARRIER"] == ["AA", "DL", "UA", "WN"]
    assert set(ref["known_values"]) == set(reference.CATEGORICAL)


def test_reference_survives_json_and_gives_zero_psi_on_itself():
    """Read back from JSON, the reference still matches the same flights bin by bin."""
    sample = flights()
    ref = json.loads(json.dumps(reference.build_reference(sample)))
    for name, feature in ref["features"].items():
        current = drift.shares(drift.to_bins(sample[name], feature["binning"], feature["edges"]))
        assert drift.psi(feature["shares"], current) == 0.0

"""The offline label and row-filter columns must not survive as model input columns."""

import pandas as pd

from src.training import dataset


def test_load_month_drops_outcomes_after_building_target(tmp_path):
    pd.DataFrame({
        "FL_DATE": ["1/1/2022 12:00:00 AM"],
        "DISTANCE": [500.0],
        "ARR_DELAY": [20.0],
        "CANCELLED": [0.0],
        "DIVERTED": [0.0],
    }).to_csv(tmp_path / "ontime_2022_01.csv", index=False)

    loaded = dataset._load_month(tmp_path / "ontime_2022_01.csv", ["DISTANCE"], categorical=[])

    assert list(loaded.columns) == ["DISTANCE", "FL_DATE", "target"]
    assert loaded["target"].iloc[0] == "moderate_delay"

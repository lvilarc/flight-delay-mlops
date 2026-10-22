"""train.py: overrides, the first-version data loading, and a full run on a small fake dataset."""

import numpy as np
import pandas as pd
import pytest
import yaml

mlflow = pytest.importorskip("mlflow")  # only installed with the train group
pytest.importorskip("lightgbm")

from src.training import dataset, train
from src.training.labels import CLASSES


@pytest.fixture
def config():
    """A fresh copy of configs/train.yaml for each test."""
    return train.load_config(train.DEFAULT_CONFIG, [])


# ---------------------------------------------------------------- overrides

def test_override_changes_only_the_run_config(config):
    """An override sets the value, read as yaml (31 is an int), and the file on disk is untouched."""
    train.apply_override(config, "models.lgbm.num_leaves=31")
    assert config["models"]["lgbm"]["num_leaves"] == 31
    assert train.load_config(train.DEFAULT_CONFIG, [])["models"]["lgbm"]["num_leaves"] != 31


def test_override_can_select_the_model_and_set_lists(config):
    """Top-level keys and list values work too."""
    train.apply_override(config, "model=logreg")
    train.apply_override(config, "features=[DISTANCE, ORIGIN]")
    assert config["model"] == "logreg"
    assert config["features"] == ["DISTANCE", "ORIGIN"]


def test_override_can_add_a_param_to_a_model_block(config):
    """A param the defaults don't list can be added inside a model block."""
    train.apply_override(config, "models.lgbm.max_depth=8")
    assert config["models"]["lgbm"]["max_depth"] == 8


@pytest.mark.parametrize("item", ["sed=1", "models.xgb.max_depth=3", "split.strategy=positional"])
def test_override_of_unknown_key_is_rejected(config, item):
    """A key that is not in the config is a typo, not a new setting."""
    with pytest.raises(KeyError, match="is not in the config"):
        train.apply_override(config, item)


def test_override_without_equals_is_rejected(config):
    """Overrides must be key=value."""
    with pytest.raises(ValueError, match="key=value"):
        train.apply_override(config, "model")


# ---------------------------------------------------------------- data loading

def test_split_files_are_the_calendar_months(tmp_path):
    """train = the 12 months of 2022; a missing month fails with its file name."""
    for month in range(1, 13):
        (tmp_path / f"ontime_2022_{month:02d}.csv").touch()
    files = dataset.split_files("train", tmp_path)
    assert [f.name for f in files] == [f"ontime_2022_{m:02d}.csv" for m in range(1, 13)]
    with pytest.raises(FileNotFoundError, match="ontime_2023_01.csv"):
        dataset.split_files("validation", tmp_path)


def test_feature_groups_rejects_columns_that_are_not_allowed():
    """Features changed by an override get the same check as the file (no forbidden columns)."""
    with pytest.raises(ValueError, match="ARR_TIME"):
        dataset.feature_groups(["DISTANCE", "ARR_TIME"])


def test_row_filter_matches_the_yaml(tmp_path):
    """dataset.py keeps exactly the rows that row_filter in configs/allowed_columns.yaml keeps.

    The filter is written in code; this checks it against the yaml rules on rows that test each
    rule alone (cancelled, diverted, no delay) and in combination.
    """
    rows = pd.DataFrame({
        "DISTANCE": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0],    # identifies each row
        "CANCELLED": [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        "DIVERTED": [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
        "ARR_DELAY": [5.0, np.nan, np.nan, np.nan, 20.0, 30.0, 70.0],
        "FL_DATE": "1/1/2022 12:00:00 AM",
    })
    rows.to_csv(tmp_path / "ontime_2022_01.csv", index=False)

    rule = yaml.safe_load(dataset.COLUMNS_FILE.read_text())["row_filter"]
    keep = rows[list(rule["equals"])].eq(pd.Series(rule["equals"])).all(axis=1)
    keep &= rows[rule["not_null"]].notna().all(axis=1)
    expected = sorted(rows.loc[keep, "DISTANCE"])

    loaded = dataset._load_month(tmp_path / "ontime_2022_01.csv", ["DISTANCE"], categorical=[])
    assert sorted(loaded["DISTANCE"]) == expected


# ---------------------------------------------------------------- full run

def write_fake_month(path, year, month, rng, n=30):
    """One month of fake BTS rows with all three classes, plus a cancelled and a no-delay row to filter out."""
    days = rng.integers(1, 28, n)
    delays = rng.choice([-5.0, 10.0, 30.0, 90.0], n)
    pd.DataFrame({
        "FL_DATE": [f"{month}/{d}/{year} 12:00:00 AM" for d in days],
        "MONTH": month, "DAY_OF_MONTH": days, "DAY_OF_WEEK": rng.integers(1, 8, n),
        "OP_UNIQUE_CARRIER": rng.choice(["AA", "DL", "UA"], n),
        "ORIGIN": rng.choice(["JFK", "LAX", "ORD"], n), "DEST": rng.choice(["ATL", "SEA", "DEN"], n),
        "ORIGIN_STATE_ABR": rng.choice(["NY", "CA", "IL"], n), "DEST_STATE_ABR": rng.choice(["GA", "WA", "CO"], n),
        "CRS_DEP_TIME": rng.integers(500, 2300, n), "CRS_ARR_TIME": rng.integers(600, 2359, n),
        "CRS_ELAPSED_TIME": rng.uniform(60, 300, n), "DISTANCE": rng.uniform(200, 2500, n),
        "ARR_DELAY": np.where(np.arange(n) == 0, np.nan, delays),
        "CANCELLED": np.where(np.arange(n) == 1, 1.0, 0.0), "DIVERTED": 0.0,
    }).to_csv(path / f"ontime_{year}_{month:02d}.csv", index=False)


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    """Fake raw data for train and validation, and a throwaway MLflow store."""
    raw = tmp_path / "raw"
    raw.mkdir()
    rng = np.random.default_rng(0)
    for period in pd.period_range("2022-01", "2023-06", freq="M"):
        write_fake_month(raw, period.year, period.month, rng)
    monkeypatch.setattr(dataset, "RAW_DIR", raw)
    monkeypatch.chdir(tmp_path)  # a sqlite store puts artifacts in ./mlruns
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")


@pytest.mark.parametrize("overrides", [
    ["model=dummy"],
    ["model=dummy", "models.dummy.strategy=stratified"],
    ["model=logreg"],
    ["model=lgbm", "models.lgbm.n_estimators=5", "models.lgbm.min_child_samples=2"],
])
def test_full_run_logs_and_registers_a_working_model(fake_env, overrides):
    """A run trains, logs the D-006 metrics and the config with overrides, and registers a model the API can use."""
    version = train.main(overrides)

    client = mlflow.MlflowClient()
    model_version = client.get_model_version_by_alias("flight-delay", "challenger")
    assert int(model_version.version) == version

    run = client.get_run(model_version.run_id)
    assert run.data.params["model"] == overrides[0].removeprefix("model=")
    # The fake data has random days, so the exact first/last days vary; the months must not
    assert run.data.params["train_start"].startswith("2022-01")
    assert run.data.params["train_end"].startswith("2022-12")
    assert run.data.params["val_start"].startswith("2023-01")
    assert run.data.params["val_end"].startswith("2023-06")
    assert 0 <= run.data.metrics["macro_f1"] <= 1

    # The served model takes raw columns typed as src/api/schemas.py sends them: int, float, str
    loaded = mlflow.pyfunc.load_model("models:/flight-delay@challenger")
    request = pd.DataFrame([{
        "CRS_DEP_TIME": 1015, "CRS_ARR_TIME": 1209, "CRS_ELAPSED_TIME": 114.0, "DISTANCE": 425.0,
        "OP_UNIQUE_CARRIER": "AA", "ORIGIN": "BOS", "DEST": "ATL",    # BOS was never seen in training
        "ORIGIN_STATE_ABR": "MA", "DEST_STATE_ABR": "GA",
        "MONTH": 7, "DAY_OF_WEEK": 3, "DAY_OF_MONTH": 15,
    }])
    assert loaded.predict(request)[0] in CLASSES

"""train.py: overrides, the data loading, and full runs (calendar and cross-validated) on a small fake dataset."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
import yaml

mlflow = pytest.importorskip("mlflow")  # only installed with the train group
pytest.importorskip("lightgbm")

from src.training import dataset, history_experiment, splits, train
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


@pytest.mark.parametrize("item", ["sed=1", "models.xgb.max_depth=3", "split.folds=5"])
def test_override_of_unknown_key_is_rejected(config, item):
    """A key that is not in the config is a typo, not a new setting."""
    with pytest.raises(KeyError, match="is not in the config"):
        train.apply_override(config, item)


def test_override_without_equals_is_rejected(config):
    """Overrides must be key=value."""
    with pytest.raises(ValueError, match="key=value"):
        train.apply_override(config, "model")


# ---------------------------------------------------------------- data loading

def test_month_files_cover_the_period(tmp_path):
    """A period needs every month it touches; a missing month fails with its file name."""
    for month in range(1, 13):
        (tmp_path / f"ontime_2022_{month:02d}.csv").touch()
    files = dataset.month_files((date(2022, 3, 15), date(2022, 5, 2)), tmp_path)
    assert [f.name for f in files] == ["ontime_2022_03.csv", "ontime_2022_04.csv", "ontime_2022_05.csv"]
    with pytest.raises(FileNotFoundError, match="ontime_2023_01.csv"):
        dataset.month_files((date(2022, 12, 1), date(2023, 1, 31)), tmp_path)


def test_available_days_span_the_raw_months(tmp_path):
    """From the first day of the first CSV's month to the last day of the last one's."""
    for name in ("ontime_2022_02.csv", "ontime_2022_01.csv", "ontime_2023_06.csv"):
        (tmp_path / name).touch()
    assert dataset.available_days(tmp_path) == (date(2022, 1, 1), date(2023, 6, 30))


def test_load_period_keeps_only_its_days_sorted_and_rows_in_cuts_by_day(tmp_path):
    """load_period drops days outside the period and sorts by FL_DATE; rows_in includes both edge days."""
    days = [20, 3, 15, 3, 28, 10]                        # unsorted, as a CSV may be
    pd.DataFrame({
        "FL_DATE": [f"1/{d}/2022 12:00:00 AM" for d in days],
        "DISTANCE": [float(d) for d in days],
        "ARR_DELAY": 0.0, "CANCELLED": 0.0, "DIVERTED": 0.0,
    }).to_csv(tmp_path / "ontime_2022_01.csv", index=False)

    loaded = dataset.load_period((date(2022, 1, 3), date(2022, 1, 20)), ["DISTANCE"], tmp_path)
    assert list(loaded.FL_DATE.dt.day) == [3, 3, 10, 15, 20]
    assert list(dataset.rows_in(loaded, (date(2022, 1, 10), date(2022, 1, 15))).FL_DATE.dt.day) == [10, 15]
    assert {"ARR_DELAY", "CANCELLED", "DIVERTED"}.isdisjoint(loaded.columns)
    assert "target" in loaded.columns


def test_load_period_can_return_only_configured_history_columns(tmp_path):
    pd.DataFrame({
        "FL_DATE": ["1/1/2022 12:00:00 AM"],
        "DISTANCE": [100.0],
        "ARR_DELAY": [25.0],
        "CANCELLED": [0.0],
        "DIVERTED": [0.0],
    }).to_csv(tmp_path / "ontime_2022_01.csv", index=False)

    loaded = dataset.load_period(
        (date(2022, 1, 1), date(2022, 1, 1)),
        ["DISTANCE"],
        tmp_path,
        history_only=["ARR_DELAY"],
    )
    assert loaded["ARR_DELAY"].tolist() == [25.0]
    assert loaded["target"].tolist() == ["moderate_delay"]
    assert "ARR_DELAY" not in dataset.load_period(
        (date(2022, 1, 1), date(2022, 1, 1)), ["DISTANCE"], tmp_path
    )


def test_load_period_rejects_non_history_only_columns(tmp_path):
    with pytest.raises(ValueError, match="history_only"):
        dataset.load_period((date(2022, 1, 1), date(2022, 1, 1)), ["DISTANCE"], tmp_path,
                            history_only=["ARR_TIME"])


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


def registered_run(version):
    """The run that registered a version, checking registering moved no alias (D-006)."""
    client = mlflow.MlflowClient()
    model_version = client.get_model_version("flight-delay", str(version))
    assert not model_version.aliases
    return client.get_run(model_version.run_id)


def fold_runs(run):
    """The fold runs nested under a run, in fold order."""
    return mlflow.MlflowClient().search_runs(
        [run.info.experiment_id], f"tags.mlflow.parentRunId = '{run.info.run_id}'",
        order_by=["attributes.run_name ASC"],
    )


@pytest.mark.parametrize("overrides", [
    ["model=dummy"],
    ["model=dummy", "models.dummy.strategy=stratified"],
    ["model=logreg"],
    ["model=lgbm", "models.lgbm.n_estimators=5", "models.lgbm.min_child_samples=2"],
    ["model=dummy", "split.strategy=blocked"],
    ["model=logreg", "models.logreg.class_weight=balanced", "decision.rule=argmax"],   # as before D-011
])
def test_cross_validated_run_logs_folds_and_registers_a_working_model(fake_env, overrides):
    """A run with folds (expanding by default) logs one nested run per fold and their mean on the parent,
    and registers a model trained on the whole development period that the API can use."""
    version = train.main(overrides)
    run = registered_run(version)
    assert run.data.params["model"] == overrides[0].removeprefix("model=")

    folds = fold_runs(run)
    assert [f.info.run_name for f in folds] == ["fold-1", "fold-2", "fold-3"]
    assert run.data.metrics["macro_f1"] == pytest.approx(np.mean([f.data.metrics["macro_f1"] for f in folds]))
    assert run.data.metrics["expected_cost"] == pytest.approx(
        np.mean([f.data.metrics["expected_cost"] for f in folds]))
    assert {"macro_f1_std", "expected_cost_std", "log_loss"} <= set(run.data.metrics)
    rule = next((o.removeprefix("decision.rule=") for o in overrides if o.startswith("decision.rule=")), "min_cost")
    assert run.data.params["decision_rule"] == rule
    assert run.data.params["decision_cost"] == "[[0, 1, 2], [3, 0, 1], [4, 1, 0]]"

    # The registered model trained on every development day, all before the test
    assert run.data.params["train_start"] == folds[0].data.params["train_start"] == "2022-01-01"
    assert run.data.params["train_end"] == folds[-1].data.params["val_end"]
    assert run.data.params["train_end"] < run.data.params["test_start"]
    assert_api_can_use(version)


def test_calendar_run_is_one_holdout(fake_env):
    """calendar trains once on 2022, scores on 2023 Jan-Jun, registers that model, and has no fold runs."""
    version = train.main(["model=dummy", "split.strategy=calendar"])
    run = registered_run(version)
    params = run.data.params
    assert (params["train_start"], params["train_end"]) == ("2022-01-01", "2022-12-31")
    assert (params["val_start"], params["val_end"]) == ("2023-01-01", "2023-06-30")
    assert (params["test_start"], params["n_folds"]) == ("2023-07-01", "1")
    assert 0 <= run.data.metrics["macro_f1"] <= 1
    assert not fold_runs(run)
    assert_api_can_use(version)


def test_no_register_logs_the_model_but_leaves_the_registry_alone(fake_env):
    """--no-register (branch experiments, D-019): the run and its model are logged, but no version is
    created, so it can never be tested or promoted."""
    version = train.main(["model=dummy"])
    assert train.main(["--no-register", "model=dummy"]) is None

    client = mlflow.MlflowClient()
    assert len(client.search_model_versions("name = 'flight-delay'")) == 1
    runs = client.search_runs([registered_run(version).info.experiment_id], "tags.mlflow.parentRunId IS NULL",
                              order_by=["attributes.start_time DESC"])
    latest = runs[0]
    assert latest.info.run_id != registered_run(version).info.run_id
    assert mlflow.pyfunc.load_model(f"runs:/{latest.info.run_id}/model") is not None


def test_history_experiment_logs_metrics_without_logging_or_registering_model(fake_env):
    """Research runs compare folds but do not produce a production-eligible model."""
    run_id, metrics = history_experiment.run([
        "--variant", "origin-7d",
        "models.lgbm.class_weight=balanced",
        "models.lgbm.n_estimators=5",
        "models.lgbm.min_child_samples=2",
        "decision.rule=argmax",
    ])

    client = mlflow.MlflowClient()
    run = client.get_run(run_id)
    assert run.data.metrics["macro_f1"] == pytest.approx(metrics["macro_f1"])
    assert run.data.params["history_variant"] == "origin-7d"
    assert run.data.tags["production_candidate"] == "false"
    assert "model" not in {artifact.path for artifact in client.list_artifacts(run_id)}
    assert not client.search_model_versions("name = 'flight-delay'")


def test_unknown_split_strategy_fails_before_loading(fake_env):
    """A typo in split.strategy fails with the valid names, before any data is read or run is started."""
    with pytest.raises(ValueError, match="expected one of"):
        train.main(["split.strategy=positional"])


def test_training_loads_development_only_not_the_test_period(fake_env, monkeypatch):
    """Training loads only the development days, so the test tail stays unseen for promotion."""
    loaded_periods = []
    original_load_period = dataset.load_period

    def observe_load(period, features, raw_dir=dataset.RAW_DIR):
        loaded_periods.append(period)
        return original_load_period(period, features, raw_dir)

    monkeypatch.setattr(dataset, "load_period", observe_load)
    available = dataset.available_days(dataset.RAW_DIR)
    plan = splits.make_plan("expanding", available, n_folds=3, test_ratio=0.15)

    train.main(["--no-register", "model=dummy"])

    assert loaded_periods == [plan.development]


def assert_api_can_use(version):
    """The version takes raw columns typed as src/api/schemas.py sends them (int, float, str)."""
    loaded = mlflow.pyfunc.load_model(f"models:/flight-delay/{version}")
    request = pd.DataFrame([{
        "CRS_DEP_TIME": 1015, "CRS_ARR_TIME": 1209, "CRS_ELAPSED_TIME": 114.0, "DISTANCE": 425.0,
        "OP_UNIQUE_CARRIER": "AA", "ORIGIN": "BOS", "DEST": "ATL",    # BOS was never seen in training
        "ORIGIN_STATE_ABR": "MA", "DEST_STATE_ABR": "GA",
        "MONTH": 7, "DAY_OF_WEEK": 3, "DAY_OF_MONTH": 15,
    }])
    assert loaded.predict(request)[0] in CLASSES

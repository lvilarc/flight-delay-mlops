"""retrain.py and holdout.py together: a champion is retrained and both are scored on the same live dates."""

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

mlflow = pytest.importorskip("mlflow")  # only installed with the train group
pytest.importorskip("lightgbm")

from src.monitoring import reference
from src.training import holdout, live, retrain, tracking, train
from tests.test_train import assert_api_can_use, fake_env  # noqa: F401 - fake_env is a fixture

OVERRIDES = ["model=lgbm", "models.lgbm.n_estimators=5", "models.lgbm.min_child_samples=2",
             "decision.cost=[[0, 2, 4], [1, 0, 4], [1, 2, 0]]"]


def live_flights(days, per_day=30):
    """A live file of `days` complete flight dates after the fake raw data (it ends on 2023-06-30), and one arriving."""
    rng = np.random.default_rng(1)
    n = (days + 1) * per_day
    return pd.DataFrame({
        "request_id": [f"r{i // per_day:03d}" for i in range(n)], "index": [i % per_day for i in range(n)],
        "FL_DATE": [date(2024, 2, 17) + timedelta(days=i // per_day) for i in range(n)],
        "CRS_DEP_TIME": rng.integers(500, 559, n), "CRS_ARR_TIME": rng.integers(600, 659, n),
        "CRS_ELAPSED_TIME": rng.uniform(60, 300, n), "DISTANCE": rng.uniform(200, 2500, n),
        "OP_UNIQUE_CARRIER": rng.choice(["AA", "DL", "NK"], n), "ORIGIN": rng.choice(["JFK", "LAX"], n),
        "DEST": rng.choice(["ATL", "SEA"], n), "ORIGIN_STATE_ABR": "NY", "DEST_STATE_ABR": "GA",
        "label": rng.choice(["on_time", "moderate_delay", "severe_delay"], n),
    })


@pytest.fixture
def champion(fake_env, tmp_path, monkeypatch):  # noqa: F811 - the fixture imported above
    """A trained and promoted model, and 8 complete live dates."""
    file = tmp_path / "live.csv"
    live_flights(days=8).to_csv(file, index=False)
    monkeypatch.setattr(live, "LIVE_FILE", file)
    version = str(train.main(OVERRIDES))
    mlflow.MlflowClient().set_registered_model_alias("flight-delay", "champion", version)
    return version


def test_weights_count_live_flights_more():
    days = pd.Series(pd.to_datetime(["2023-12-31", "2024-02-17"]))
    assert retrain.flight_weights(days, date(2023, 12, 31), 5).tolist() == [1.0, 5.0]


def test_a_retraining_keeps_the_settings_and_changes_only_the_data(champion, tmp_path):
    dvc_file = tmp_path / "live.dvc"
    dvc_file.write_text("outs:\n- md5: abc.dir\n")
    version = retrain.main(["--reason", "performance dropped", "--live-version-file", str(dvc_file)])

    old, new = (mlflow.MlflowClient().get_run(tracking.version_run(str(v))) for v in (champion, version))
    for param in ("model", "features", "seed", "n_estimators", "decision_cost"):
        assert new.data.params[param] == old.data.params[param]
    assert new.data.params["decision_cost"] == "[[0, 2, 4], [1, 0, 4], [1, 2, 0]]"      # not the config file's

    # 8 complete dates from 17 Feb: the last 5 are the test, the first 3 (30 flights each) are trained on
    assert (new.data.params["train_start"], new.data.params["train_end"]) == ("2022-01-01", "2024-02-19")
    assert (new.data.params["test_start"], new.data.params["test_end"]) == ("2024-02-20", "2024-02-24")
    assert (new.data.params["live_flights"], new.data.params["live_weight"]) == ("90", "5")
    assert new.data.tags["retrained_from"] == champion
    assert new.data.tags["retrain_reason"] == "performance dropped"
    assert "abc.dir" in mlflow.artifacts.load_text(f"runs:/{new.info.run_id}/live.dvc")
    assert tracking.alias_version("champion") == champion                               # moves no alias
    assert_api_can_use(version)


def test_holdout_scores_both_models_on_the_same_dates_and_keeps_the_champions_score(champion):
    holdout.main(["--version", champion])                       # its own test, in 2023
    before = mlflow.MlflowClient().get_run(tracking.version_run(champion)).data.metrics["test_macro_f1"]
    version = str(retrain.main([]))
    reference.main(["--version", version])                      # needs the live days it was trained on
    report = holdout.main(["--version", version, "--challenger"])

    assert report["period"] == {"start": "2024-02-20", "end": "2024-02-24"}
    assert report["flights"] == 150
    assert set(report["subgroups"]) == {"OP_UNIQUE_CARRIER", "ORIGIN"}
    assert tracking.alias_version("challenger") == version
    after = mlflow.MlflowClient().get_run(tracking.version_run(champion)).data.metrics["test_macro_f1"]
    assert after == before

    experiment = mlflow.get_experiment_by_name(tracking.COMPARISON_EXPERIMENT)
    run = mlflow.MlflowClient().search_runs([experiment.experiment_id])[0]
    assert (run.data.params["candidate"], run.data.params["champion"]) == (version, champion)
    assert run.data.metrics["candidate_macro_f1"] == pytest.approx(report["metrics"]["macro_f1"])
    assert run.data.metrics["diff_macro_f1"] == pytest.approx(
        run.data.metrics["candidate_macro_f1"] - run.data.metrics["champion_macro_f1"])
    saved = json.loads(mlflow.artifacts.load_text(f"runs:/{run.info.run_id}/comparison.json"))
    assert len(saved["candidate"]["per_date"]) == len(saved["champion"]["per_date"]) == 5


def test_no_second_retraining_until_there_are_new_labelled_dates(champion):
    first = retrain.main([])
    assert retrain.main([]) is None
    assert retrain.main(["--force"]) == first + 1

    live_flights(days=13).to_csv(live.LIVE_FILE, index=False)       # 5 dates later
    version = retrain.main([])
    params = tracking.run_params(tracking.version_run(str(version)))
    assert (params["train_end"], params["test_start"]) == ("2024-02-24", "2024-02-25")


def test_a_model_is_never_tested_on_days_the_champion_trained_on(champion):
    """After a retrained champion, the 2023 test of a model trained by hand is no longer fair: the live dates are used."""
    retrained = str(retrain.main([]))
    mlflow.MlflowClient().set_registered_model_alias("flight-delay", "champion", retrained)
    by_hand = str(train.main(OVERRIDES))
    report = holdout.main(["--version", by_hand])
    assert report["period"] == {"start": "2024-02-20", "end": "2024-02-24"}


def test_without_a_champion_there_is_nothing_to_retrain(fake_env, tmp_path, monkeypatch):  # noqa: F811
    file = tmp_path / "live.csv"
    live_flights(days=8).to_csv(file, index=False)
    monkeypatch.setattr(live, "LIVE_FILE", file)
    tracking.mlflow.MlflowClient().create_registered_model("flight-delay")
    with pytest.raises(RuntimeError, match="No champion"):
        retrain.main([])

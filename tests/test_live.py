"""live.py: the live logs as training data, on hand-made logs."""

import json
from datetime import date, timedelta

import pandas as pd
import pytest

from src.training import dataset, live

LAST_RAW = date(2023, 12, 31)
FIRST = date(2024, 2, 17)
FEATURES = ["DISTANCE", "CRS_DEP_TIME", "ORIGIN", "MONTH", "DAY_OF_WEEK"]


def write_logs(folder, days, per_day=20, unlabelled=()):
    """Logs of `days` flight dates, `per_day` flights each. (day, index) pairs in `unlabelled` get no label."""
    predictions, labels = [], []
    for day in range(days):
        for index in range(per_day):
            key = {"request_id": f"r{day:02d}", "mode": "live", "index": index}
            predictions.append({**key, "model_version": "9", "source": "fallback", "prediction": "on_time", "record": {
                "FL_DATE": str(FIRST + timedelta(days=day)), "CRS_DEP_TIME": 600 + index, "CRS_ARR_TIME": 2400,
                "CRS_ELAPSED_TIME": 90.0, "DISTANCE": 500.0, "OP_UNIQUE_CARRIER": "AA", "ORIGIN": "JFK", "DEST": "LAX",
                "ORIGIN_STATE_ABR": "NY", "DEST_STATE_ABR": "CA"}})
            if (day, index) not in unlabelled:
                labels.append({**key, "label": ["on_time", "moderate_delay", "severe_delay"][index % 3]})
    for kind, lines in (("predictions", predictions), ("labels", labels)):
        (folder / f"{kind}-live-2026-12-06-1.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    return folder


def snapshot(folder, **kwargs):
    """The checked live flights of hand-made logs."""
    return live.validate(live.collect(write_logs(folder, **kwargs)), LAST_RAW)


def test_unlabelled_flights_stay_in_the_file_with_an_empty_label(tmp_path):
    flights = snapshot(tmp_path, days=2, unlabelled={(1, 0)})
    assert len(flights) == 40
    assert flights["label"].isna().sum() == 1


def test_the_same_logs_give_the_same_file(tmp_path):
    """DVC versions the file by its content: no new data, no new version."""
    write_logs(tmp_path, days=2)
    files = [live.main(["--logs", str(tmp_path), "--out", str(tmp_path / name), "--after", "2023-12-31"])
             for name in ("a.csv", "b.csv")]
    assert files[0].read_bytes() == files[1].read_bytes()
    assert len(live.read(files[0])) == 40


def test_a_few_broken_rows_are_dropped_and_many_stop_everything(tmp_path):
    flights = live.collect(write_logs(tmp_path, days=10))
    flights.loc[0, "DISTANCE"] = -1.0
    assert len(live.validate(flights, LAST_RAW)) == 199
    flights.loc[:9, "CRS_DEP_TIME"] = 1275              # 12:75 is not a time
    with pytest.raises(ValueError, match="CRS_DEP_TIME is not a time"):
        live.validate(flights, LAST_RAW)


def test_flights_already_in_the_raw_data_are_refused(tmp_path):
    with pytest.raises(ValueError, match="already in data/raw"):
        live.validate(live.collect(write_logs(tmp_path, days=2)), after=date(2024, 2, 29))


def test_logs_without_flights_or_labels_are_refused(tmp_path):
    with pytest.raises(ValueError, match="No live flight in the logs"):
        live.validate(live.collect(tmp_path), LAST_RAW)
    with pytest.raises(ValueError, match="has its label yet"):
        snapshot(tmp_path, days=1, unlabelled={(0, i) for i in range(20)})


def test_the_test_is_the_newest_labelled_dates_and_training_stops_before(tmp_path):
    """10 dates: the 10th is still arriving and the 8th misses 2 of 20 labels, so the test is the 4th, 5th,
    6th, 7th and 9th, and training ends on the 3rd even though a label is missing there."""
    flights = snapshot(tmp_path, days=10, unlabelled={(7, 0), (7, 1), (2, 0), (2, 1)})
    train_end, test = live.split_dates(flights, n_test=5)
    assert train_end == FIRST + timedelta(days=2)
    assert test == (FIRST + timedelta(days=3), FIRST + timedelta(days=8))


def test_too_few_labelled_dates_fail(tmp_path):
    with pytest.raises(ValueError, match="The test needs 5"):
        live.split_dates(snapshot(tmp_path, days=4), n_test=5)
    with pytest.raises(ValueError, match="nothing new to train on"):
        live.split_dates(snapshot(tmp_path, days=6), n_test=5)


@pytest.fixture
def stored(tmp_path):
    """December 2023 in data/raw and a live file of 10 dates, one of them with 90% of its labels."""
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame({
        "FL_DATE": ["12/30/2023 12:00:00 AM", "12/31/2023 12:00:00 AM"], "DISTANCE": [100.0, 200.0],
        "CRS_DEP_TIME": [800, 900], "ORIGIN": ["ORD", "ATL"], "MONTH": 12, "DAY_OF_WEEK": [6, 7],
        "ARR_DELAY": [0.0, 20.0], "CANCELLED": 0.0, "DIVERTED": 0.0,
    }).to_csv(raw / "ontime_2023_12.csv", index=False)
    file = tmp_path / "flights.csv"
    snapshot(tmp_path, days=10, unlabelled={(7, 0), (7, 1)}).to_csv(file, index=False)
    return {"raw_dir": raw, "live_file": file}


def test_a_period_joins_raw_and_live_flights_with_the_raw_types(stored):
    flights = live.load_days((date(2023, 12, 31), FIRST), FEATURES, **stored)
    raw = dataset.load_period((date(2023, 12, 30), LAST_RAW), FEATURES, stored["raw_dir"])
    assert len(flights) == 1 + 20
    assert flights["FL_DATE"].is_monotonic_increasing
    assert list(flights.columns) == list(raw.columns)
    for column in ("DISTANCE", "CRS_DEP_TIME", "MONTH", "DAY_OF_WEEK"):
        assert flights[column].dtype == raw[column].dtype
    assert isinstance(flights["ORIGIN"].dtype, pd.CategoricalDtype)
    assert flights["target"].dtype == raw["target"].dtype
    assert flights.iloc[-1][["MONTH", "DAY_OF_WEEK"]].tolist() == [2, 6]        # 17 Feb 2024 was a Saturday


def test_only_a_test_leaves_out_the_dates_missing_labels(stored):
    period = (FIRST + timedelta(days=6), FIRST + timedelta(days=8))
    assert len(live.load_days(period, FEATURES, **stored)) == 20 + 18 + 20
    assert len(live.load_days(period, FEATURES, whole_dates=True, **stored)) == 20 + 20


def test_a_period_inside_the_raw_data_needs_no_live_file(stored):
    flights = live.load_days((date(2023, 12, 30), LAST_RAW), FEATURES, raw_dir=stored["raw_dir"],
                             live_file="does-not-exist.csv")
    assert len(flights) == 2

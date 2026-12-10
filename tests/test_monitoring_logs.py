"""logs.py and windows.py: reading the live logs and cutting the windows, on hand-made files."""

import json
from datetime import date, timedelta

import pandas as pd

from src.monitoring import logs, windows


def write(path, lines):
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def prediction(request_id, index, fl_date, carrier="AA", source="model", predicted="on_time"):
    return {"request_id": request_id, "mode": "live", "index": index, "model_version": "9",
            "source": source, "prediction": predicted, "probabilities": None,
            "record": {"FL_DATE": fl_date, "OP_UNIQUE_CARRIER": carrier, "TAIL_NUM": "N1"}}


def label(request_id, index, value="on_time"):
    return {"request_id": request_id, "mode": "live", "index": index, "label": value, "outcome": {}}


def test_only_recent_live_files_are_read(tmp_path):
    for name in ["predictions-live-2026-12-03-1.jsonl", "predictions-live-2026-12-06-1.jsonl",
                 "predictions-live-2026-12-07-7.jsonl", "predictions-sandbox-2026-12-07-1.jsonl",
                 "labels-live-2026-12-07-1.jsonl", "predictions-2026-12-07-1.jsonl"]:
        (tmp_path / name).touch()
    found = logs.recent_files(tmp_path, "predictions", today=date(2026, 12, 7), days=4)
    assert [p.name for p in found] == ["predictions-live-2026-12-06-1.jsonl", "predictions-live-2026-12-07-7.jsonl"]


def test_predictions_keep_the_features_and_drop_repeated_flights(tmp_path):
    path = tmp_path / "predictions-live-2026-12-07-1.jsonl"
    write(path, [prediction("r1", 0, "2024-02-20", "UA"), prediction("r1", 1, "2024-02-20"),
                 prediction("r1", 0, "2024-02-20", "DL")])          # r1/0 sent again
    flights = logs.read_predictions([path], ["OP_UNIQUE_CARRIER"])
    assert len(flights) == 2
    assert flights.loc[0, "OP_UNIQUE_CARRIER"] == "UA"              # the first line wins
    assert flights.loc[0, "FL_DATE"] == date(2024, 2, 20)
    assert list(flights.columns) == ["request_id", "index", "model_version", "source", "prediction",
                                     "FL_DATE", "OP_UNIQUE_CARRIER"]


def test_a_line_cut_short_is_skipped(tmp_path):
    path = tmp_path / "predictions-live-2026-12-07-1.jsonl"
    path.write_text(json.dumps(prediction("r1", 0, "2024-02-20")) + "\n" + '{"request_id": "r1", "ind')
    assert len(logs.read_predictions([path], [])) == 1


def test_join_leaves_the_label_empty_until_it_arrives(tmp_path):
    preds = tmp_path / "predictions-live-2026-12-07-1.jsonl"
    labs = tmp_path / "labels-live-2026-12-07-1.jsonl"
    write(preds, [prediction("r1", 0, "2024-02-20"), prediction("r1", 1, "2024-02-20")])
    write(labs, [label("r1", 1, "severe_delay"), label("r1", 1, "severe_delay")])
    flights = logs.join(logs.read_predictions([preds], []), logs.read_labels([labs]))
    assert flights["label"].isna().tolist() == [True, False]
    assert flights.loc[1, "label"] == "severe_delay"


def flights_on(dates, labeled=1.0, per_date=100):
    """`per_date` flights on each date; the first `labeled` share of each date has its label."""
    rows = []
    for day in dates:
        for i in range(per_date):
            rows.append({"FL_DATE": day, "label": "on_time" if i < labeled * per_date else None})
    return pd.DataFrame(rows)


DAYS = [date(2024, 2, 1) + timedelta(days=i) for i in range(10)]


def test_the_newest_date_is_still_arriving():
    assert windows.complete_dates(flights_on(DAYS[:3])) == DAYS[:2]


def test_drift_window_is_the_last_7_complete_dates():
    window = windows.drift_window(flights_on(DAYS))           # dates 1..10, the 10th still arriving
    assert sorted(window["FL_DATE"].unique()) == DAYS[2:9]


def test_no_window_before_7_complete_dates():
    assert windows.drift_window(flights_on(DAYS[:7])).empty  # only 6 complete


def test_performance_waits_for_the_labels_of_a_date():
    """The last 3 complete dates have only half their labels: the window ends before them."""
    flights = pd.concat([flights_on(DAYS[:7]), flights_on(DAYS[7:], labeled=0.5)])
    assert windows.labeled_dates(flights) == DAYS[:7]
    assert sorted(windows.performance_window(flights)["FL_DATE"].unique()) == DAYS[:7]


def test_performance_starts_with_the_first_labelled_date():
    window = windows.performance_window(flights_on(DAYS[:3]))     # only 2 complete dates
    assert sorted(window["FL_DATE"].unique()) == DAYS[:2]


def test_one_lost_label_does_not_hold_a_date_back():
    flights = flights_on(DAYS[:8], labeled=0.99)
    window = windows.performance_window(flights)
    assert sorted(window["FL_DATE"].unique()) == DAYS[:7]
    assert window["label"].notna().all()                     # only flights with a label are scored

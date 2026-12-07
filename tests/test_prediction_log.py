"""Tests for the prediction log (D-013): building the lines, and appending them to files."""

import json
import os
from datetime import UTC, datetime

import pytest

from src.api.prediction_log import (
    PredictionLog,
    build_label_lines,
    build_prediction_lines,
    build_rejected_line,
)

SERVED_AT = datetime(2026, 12, 3, 14, 3, 12, tzinfo=UTC)

FLIGHT_WN = {
    "FL_DATE": "2024-02-14",
    "OP_UNIQUE_CARRIER": "WN",
    "OP_CARRIER_FL_NUM": 1234,          # not a model feature: the schema drops it, the log keeps it
    "ORIGIN": "MCO",
    "DEST": "ATL",
    "CRS_DEP_TIME": 930,
}
FLIGHT_DL = {**FLIGHT_WN, "OP_UNIQUE_CARRIER": "DL", "OP_CARRIER_FL_NUM": 777, "ORIGIN": "ATL", "DEST": "LGA"}


def two_lines():
    return build_prediction_lines(
        [FLIGHT_WN, FLIGHT_DL],
        ["on_time", "moderate_delay"],
        sources=["model", "fallback"],
        request_id="req-1",
        served_at=SERVED_AT,
        model_version="3",
        run_id="run-abc",
    )


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


# ---------------------------------------------------------------- Building the lines


def test_one_line_per_flight_in_input_order():
    """Each flight gets its own line, with the prediction made for it and its position in the batch."""
    lines = two_lines()
    assert [line["index"] for line in lines] == [0, 1]
    assert [line["prediction"] for line in lines] == ["on_time", "moderate_delay"]
    assert [line["record"]["OP_UNIQUE_CARRIER"] for line in lines] == ["WN", "DL"]


def test_line_carries_request_and_model_lineage():
    """Every line says which request it came from, when, which model answered, and who (model or fallback)."""
    line = two_lines()[0]
    assert line["request_id"] == "req-1"
    assert line["served_at"] == "2026-12-03T14:03:12+00:00"
    assert line["model_version"] == "3"
    assert line["run_id"] == "run-abc"
    assert line["source"] == "model"
    assert line["probabilities"] is None


def test_source_is_per_flight():
    """In one batch, a flight answered by the fallback keeps its own source next to the model's."""
    assert [line["source"] for line in two_lines()] == ["model", "fallback"]


def test_record_keeps_columns_outside_the_schema():
    """The flight number is not a feature, but the join with the labels needs it."""
    assert two_lines()[0]["record"]["OP_CARRIER_FL_NUM"] == 1234


def test_prediction_lines_include_mode():
    lines = build_prediction_lines(
        [FLIGHT_WN],
        ["on_time"],
        sources=["model"],
        request_id="req-sandbox",
        served_at=SERVED_AT,
        model_version="3",
        run_id="run-abc",
        mode="sandbox",
    )

    assert lines[0]["mode"] == "sandbox"


def test_label_lines_preserve_join_keys_and_order():
    lines = build_label_lines(
        ["on_time", "severe_delay"],
        [{"ARR_DELAY": -1.0}, {"ARR_DELAY": 90.0}],
        request_id="req-1",
        mode="live",
        received_at=SERVED_AT,
    )

    assert [(line["request_id"], line["mode"], line["index"]) for line in lines] == [
        ("req-1", "live", 0),
        ("req-1", "live", 1),
    ]
    assert [line["label"] for line in lines] == ["on_time", "severe_delay"]
    assert [line["outcome"] for line in lines] == [{"ARR_DELAY": -1.0}, {"ARR_DELAY": 90.0}]


def test_label_lines_reject_mismatched_counts():
    with pytest.raises(ValueError, match="labels but .* outcomes"):
        build_label_lines(
            ["on_time"],
            [{}, {}],
            request_id="req-1",
            mode="live",
            received_at=SERVED_AT,
        )


def test_rejected_line_keeps_body_as_text():
    """A rejected body may not even be JSON, so it is kept as text, next to the errors."""
    line = build_rejected_line(
        b'{"instances": [ broken',
        [{"field": "body", "message": "JSON decode error", "type": "json_invalid"}],
        request_id="req-2",
        received_at=SERVED_AT,
    )
    assert line["body"] == '{"instances": [ broken'
    assert line["errors"][0]["type"] == "json_invalid"
    assert line["received_at"] == "2026-12-03T14:03:12+00:00"


# ---------------------------------------------------------------- Writing the files


def test_append_writes_file_of_the_day_and_process(tmp_path):
    """Lines land in predictions-<day>-<pid>.jsonl, one JSON object per line."""
    log = PredictionLog(tmp_path)
    assert log.append("predictions", two_lines(), SERVED_AT) is True

    path = tmp_path / f"predictions-2026-12-03-{os.getpid()}.jsonl"
    assert read_lines(path) == two_lines()


def test_append_adds_to_the_end_of_an_existing_file(tmp_path):
    """A second batch on the same day is appended, never overwriting the first."""
    log = PredictionLog(tmp_path)
    log.append("predictions", two_lines(), SERVED_AT)
    log.append("predictions", two_lines(), SERVED_AT)

    assert len(read_lines(log.path("predictions", SERVED_AT.date()))) == 4


def test_rejected_go_to_their_own_file(tmp_path):
    """Rejected requests do not mix with predictions."""
    log = PredictionLog(tmp_path)
    log.append("rejected", [build_rejected_line(b"{}", [], request_id="r", received_at=SERVED_AT)], SERVED_AT)

    assert log.path("rejected", SERVED_AT.date()).is_file()
    assert not log.path("predictions", SERVED_AT.date()).exists()


def test_modes_are_written_to_separate_files(tmp_path):
    log = PredictionLog(tmp_path)
    line = two_lines()[0]

    assert log.append("predictions", [line], SERVED_AT, mode="sandbox") is True
    assert log.append("predictions", [line], SERVED_AT, mode="live") is True

    assert log.path("predictions", SERVED_AT.date(), "sandbox").is_file()
    assert log.path("predictions", SERVED_AT.date(), "live").is_file()


def test_failed_write_is_counted_not_raised(tmp_path):
    """If the folder cannot be used, append returns False and counts the failure instead of raising."""
    not_a_folder = tmp_path / "a_file"
    not_a_folder.write_text("in the way")
    log = PredictionLog(not_a_folder)

    assert log.append("predictions", two_lines(), SERVED_AT) is False
    assert log.failures == 1


def test_folder_comes_from_environment(tmp_path, monkeypatch):
    """Without an explicit folder, PREDICTION_LOG_DIR decides where the files go."""
    monkeypatch.setenv("PREDICTION_LOG_DIR", str(tmp_path / "from_env"))
    assert PredictionLog().directory == tmp_path / "from_env"

"""job.py: one full round on hand-made logs and files, read back from a throwaway Prometheus registry."""

import json
import math
from datetime import date, timedelta

import pytest
from prometheus_client import CollectorRegistry

from src.monitoring import job, reference
from tests.test_monitoring_checks import TRAINING

TODAY = date(2026, 12, 8)
FL_DATES = [date(2024, 2, 1) + timedelta(days=i) for i in range(9)]   # 8 complete, the 9th arriving
EVALUATION = {
    "metrics": {name: 0.5 for name in job.PERFORMANCE_METRICS},
    "predicted_shares": {"on_time": 1.0, "moderate_delay": 0.0, "severe_delay": 0.0},
    "subgroups": {"OP_UNIQUE_CARRIER": {"AA": {"flights": 9000, "macro_f1": 0.4}}, "ORIGIN": {}},
}


def write_files(folder, version="9"):
    folder.mkdir()
    (folder / "model_version").write_text(f"{version}\n")
    (folder / job.TEST_REPORT).write_text(json.dumps(EVALUATION))
    (folder / job.DRIFT_REFERENCE).write_text(json.dumps(reference.build_reference(TRAINING)))
    return folder


def write_logs(folder, versions=("9",), per_date=30, dates=FL_DATES):
    """per_date AA flights on each FL_DATE, all predicted and labeled on_time, served by `versions` in turn."""
    folder.mkdir()
    record = TRAINING.iloc[0].to_dict() | {"OP_UNIQUE_CARRIER": "AA"}
    preds, labels = [], []
    for d, fl_date in enumerate(dates):
        version = versions[min(d * len(versions) // len(dates), len(versions) - 1)]
        for i in range(per_date):
            key = {"request_id": f"r{d}", "mode": "live", "index": i}
            preds.append(key | {"model_version": version, "source": "model", "prediction": "on_time",
                                "record": record | {"FL_DATE": fl_date.isoformat()}})
            labels.append(key | {"label": "on_time"})
    for name, lines in (("predictions", preds), ("labels", labels)):
        (folder / f"{name}-live-{TODAY.isoformat()}-1.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    return folder


def round_on(tmp_path, **log_options):
    registry = CollectorRegistry()
    metrics = job.Metrics(registry)
    result = job.run_round(metrics, write_logs(tmp_path / "logs", **log_options), write_files(tmp_path / "files"),
                           TODAY, days=4)
    return result, registry.get_sample_value


def test_file_names_match_the_ones_tracking_logs():
    tracking = pytest.importorskip("src.training.tracking")
    assert (job.TEST_REPORT, job.DRIFT_REFERENCE) == (tracking.TEST_REPORT, tracking.DRIFT_REFERENCE)


def test_a_full_round_publishes_drift_performance_and_groups(tmp_path):
    result, value = round_on(tmp_path)
    assert result["windows"]["drift"]["flights"] == 7 * 30
    assert value("flight_monitor_window_flights", {"window": "drift"}) == 210
    assert value("flight_monitor_feature_psi", {"feature": "OP_UNIQUE_CARRIER"}) > 0.25   # only AA now
    assert value("flight_monitor_prediction_psi") == pytest.approx(0.0)
    assert value("flight_monitor_fallback_share") == 0.0
    assert value("flight_monitor_unseen_share", {"feature": "ORIGIN"}) == 0.0
    assert value("flight_monitor_performance", {"metric": "accuracy"}) == 1.0
    assert value("flight_monitor_baseline", {"metric": "accuracy"}) == 0.5
    assert value("flight_monitor_group_flights", {"group": "OP_UNIQUE_CARRIER", "value": "AA"}) == 210
    assert value("flight_monitor_group_baseline_macro_f1", {"group": "OP_UNIQUE_CARRIER", "value": "AA"}) == 0.4
    assert value("flight_monitor_version_mismatch") == 0
    assert value("flight_monitor_files_model_version") == 9
    assert value("flight_monitor_last_run_timestamp_seconds") > 0


def test_each_labelled_date_gets_its_scores(tmp_path):
    result, value = round_on(tmp_path)
    assert [day["date"] for day in result["daily"]] == [d.isoformat() for d in FL_DATES[:8]]   # the 9th is arriving
    first = {"flight_date": "2024-02-01", "model_version": "9"}
    assert value("flight_monitor_daily_flights", first) == 30
    assert value("flight_monitor_daily_performance", first | {"metric": "accuracy"}) == 1.0
    assert value("flight_monitor_daily_performance", first | {"metric": "on_time_share"}) == 1.0


def test_a_promotion_does_not_empty_the_dashboard(tmp_path):
    """v8 served the first 5 dates, v9 the rest: inputs use all of them, the scores only v9's 3 complete dates."""
    result, value = round_on(tmp_path, versions=("8", "9"))
    assert not result["version_mismatch"]
    assert value("flight_monitor_window_dates", {"window": "drift"}) == 7
    assert value("flight_monitor_feature_psi", {"feature": "DEST"}) is not None
    assert math.isnan(value("flight_monitor_prediction_psi"))                  # v9 has no 7 dates yet
    assert value("flight_monitor_window_dates", {"window": "performance"}) == 3
    assert value("flight_monitor_window_flights", {"window": "performance"}) == 90
    assert {day["model_version"] for day in result["daily"]} == {"8", "9"}


def test_logs_from_a_new_model_raise_the_mismatch_and_compare_nothing(tmp_path):
    """v14 was promoted but the files are still v9's: the job refuses to compare them."""
    result, value = round_on(tmp_path, versions=("9", "14"))
    assert result["version_mismatch"]
    assert value("flight_monitor_version_mismatch") == 1
    assert value("flight_monitor_feature_psi", {"feature": "DEST"}) is None
    assert value("flight_monitor_performance", {"metric": "macro_f1"}) is None
    assert value("flight_monitor_daily_flights", {"flight_date": "2024-02-07", "model_version": "14"}) == 30
    assert math.isnan(value("flight_monitor_prediction_psi"))


def test_with_few_dates_performance_is_scored_and_drift_waits(tmp_path):
    _, value = round_on(tmp_path, dates=FL_DATES[:5])          # only 4 complete dates
    assert value("flight_monitor_window_flights", {"window": "drift"}) == 0
    assert math.isnan(value("flight_monitor_fallback_share"))
    assert value("flight_monitor_window_dates", {"window": "performance"}) == 4
    assert value("flight_monitor_performance", {"metric": "accuracy"}) == 1.0


def test_the_test_baseline_is_published_without_any_label(tmp_path):
    _, value = round_on(tmp_path, dates=FL_DATES[:1])          # the only date is still arriving
    assert value("flight_monitor_performance", {"metric": "macro_f1"}) is None
    assert value("flight_monitor_baseline", {"metric": "macro_f1"}) == 0.5


def test_a_group_below_200_flights_is_not_published(tmp_path):
    _, value = round_on(tmp_path, per_date=20)                    # 140 flights in the window
    assert value("flight_monitor_group_flights", {"group": "OP_UNIQUE_CARRIER", "value": "AA"}) is None
    assert value("flight_monitor_performance", {"metric": "macro_f1"}) is not None

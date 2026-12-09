"""metrics.py through the API: what each request adds to /metrics (D-017 service alerts).

Counters live for the whole test session, so each test compares a value before and after.
"""

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY, CollectorRegistry

from src.api import main as api_main
from src.api import model as api_model
from src.api.main import app
from src.api.metrics import ApiMetrics
from src.api.prediction_log import PredictionLog
from tests.test_api import VALID_FLIGHT

client = TestClient(app)


@pytest.fixture(autouse=True)
def log_dir(tmp_path, monkeypatch):
    """Every test writes the API's prediction log to its own empty temporary folder, not to logs/."""
    monkeypatch.setattr(api_main, "prediction_log", PredictionLog(tmp_path / "prediction_log"))


def value(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def requests(endpoint, status):
    return value("flight_api_requests_total", endpoint=endpoint, status=status)


def test_metrics_endpoint_serves_prometheus_text():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "flight_api_model_info" in response.text
    assert "flight_api_log_write_failures_total" in response.text


def test_the_series_the_alerts_watch_exist_from_the_start():
    """A first 500 or fallback after a restart must be an increase Prometheus can see, from 0."""
    registry = CollectorRegistry()
    ApiMetrics(registry)
    assert registry.get_sample_value("flight_api_requests_total", {"endpoint": "/classify", "status": "500"}) == 0
    assert registry.get_sample_value("flight_api_requests_total", {"endpoint": "/classify", "status": "422"}) == 0
    assert registry.get_sample_value("flight_api_flights_total", {"mode": "live", "source": "fallback"}) == 0


def test_classify_counts_the_request_its_flights_and_their_classes():
    before = {
        "request": requests("/classify", "200"),
        "timed": value("flight_api_request_duration_seconds_count", endpoint="/classify"),
        "fallback": value("flight_api_flights_total", mode="sandbox", source="fallback"),
        "model": value("flight_api_flights_total", mode="sandbox", source="model"),
    }
    predicted_before = sum(value("flight_api_predictions_total", mode="sandbox", prediction=c)
                           for c in ("on_time", "moderate_delay", "severe_delay"))

    response = client.post("/classify", json={"mode": "sandbox", "instances": [VALID_FLIGHT] * 3})
    assert response.status_code == 200

    assert requests("/classify", "200") == before["request"] + 1
    assert value("flight_api_request_duration_seconds_count", endpoint="/classify") == before["timed"] + 1
    answered = (value("flight_api_flights_total", mode="sandbox", source="fallback") - before["fallback"]
                + value("flight_api_flights_total", mode="sandbox", source="model") - before["model"])
    assert answered == 3
    predicted = sum(value("flight_api_predictions_total", mode="sandbox", prediction=c)
                    for c in ("on_time", "moderate_delay", "severe_delay"))
    assert predicted == predicted_before + 3


def test_fallback_answers_are_counted_as_fallback(monkeypatch):
    """No model loaded: every flight is the heuristic's, which the fallback alert watches."""
    monkeypatch.setattr(api_model.predictor, "model", None)
    before = value("flight_api_flights_total", mode="live", source="fallback")
    client.post("/classify", json={"instances": [VALID_FLIGHT] * 2})
    assert value("flight_api_flights_total", mode="live", source="fallback") == before + 2


def test_an_invalid_request_counts_as_a_422_on_its_route():
    before = requests("/classify", "422")
    response = client.post("/classify", json={"instances": [{"FL_DATE": "2025-05-15"}]})
    assert response.status_code == 422
    assert requests("/classify", "422") == before + 1


def test_a_crash_counts_as_a_500(monkeypatch):
    def broken(instances):
        raise RuntimeError("model blew up")

    monkeypatch.setattr(api_model.predictor, "predict_with_source", broken)
    before = requests("/classify", "500")
    response = TestClient(app, raise_server_exceptions=False).post("/classify", json={"instances": [VALID_FLIGHT]})
    assert response.status_code == 500
    assert requests("/classify", "500") == before + 1


def test_unknown_paths_share_one_series():
    before = requests("other", "404")
    client.get("/wp-admin/setup.php")
    client.get("/.env")
    assert requests("other", "404") == before + 2
    assert "/wp-admin" not in client.get("/metrics").text


def test_labels_count_each_flight_outcome():
    before = value("flight_api_labels_total", mode="live")
    payload = {"request_id": "r1", "mode": "live", "labels": ["on_time", "severe_delay"],
               "outcomes": [{"ARR_DELAY": 2.0}, {"ARR_DELAY": 90.0}]}
    assert client.post("/labels", json=payload).status_code == 200
    assert value("flight_api_labels_total", mode="live") == before + 2


def test_lost_log_lines_are_published(tmp_path, monkeypatch):
    not_a_folder = tmp_path / "a_file"
    not_a_folder.write_text("in the way")
    monkeypatch.setattr(api_main, "prediction_log", PredictionLog(not_a_folder))
    client.post("/classify", json={"instances": [VALID_FLIGHT]})
    assert value("flight_api_log_write_failures_total") == 1


def test_model_info_names_the_model_being_served(monkeypatch):
    monkeypatch.setattr(api_model.predictor, "model_version", "9")
    monkeypatch.setattr(api_model.predictor, "run_id", "abc123")
    monkeypatch.setattr(api_model.predictor, "model_source", "mlflow_local")
    assert value("flight_api_model_info", model_version="9", run_id="abc123", source="mlflow_local") == 1

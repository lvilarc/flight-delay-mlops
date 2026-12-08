"""Integration and behavioral tests for the FastAPI inference API.

Verifies requirements from Section 3B of the assignment:
- Endpoint availability (GET /health)
- Batch prediction schema (POST /classify returning {classifications: [...]})
- Strict input order preservation
- Graceful handling of unseen categorical values (new airlines/airports)
- Multiple date format support (BTS CSV format vs ISO format)
- Ignoring non-feature pre-departure columns
- Meaningful HTTP 422 error responses for invalid or malformed requests
"""

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import main as api_main
from src.api import model as api_model
from src.api.main import app
from src.api.prediction_log import PredictionLog
from src.api.schemas import FlightInstance

client = TestClient(app)


@pytest.fixture(autouse=True)
def log_dir(tmp_path, monkeypatch):
    """Every test writes the API's prediction log to its own empty temporary folder, not to logs/."""
    folder = tmp_path / "prediction_log"
    monkeypatch.setattr(api_main, "prediction_log", PredictionLog(folder))
    return folder

VALID_FLIGHT = {
    "FL_DATE": "2025-05-15",
    "CRS_DEP_TIME": 930,
    "CRS_ARR_TIME": 1205,
    "CRS_ELAPSED_TIME": 155.0,
    "DISTANCE": 950.0,
    "OP_UNIQUE_CARRIER": "AA",
    "ORIGIN": "DFW",
    "DEST": "ORD",
    "ORIGIN_STATE_ABR": "TX",
    "DEST_STATE_ABR": "IL",
}

VALID_CATEGORIES = {"on_time", "moderate_delay", "severe_delay"}


def test_health_check_returns_200():
    """GET /health must return status healthy and model loading state."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data


def test_root_endpoint_returns_service_metadata():
    """GET / must return API info and documentation URL."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "Flight Delay Severity Prediction API"
    assert data["docs_url"] == "/docs"
    assert data["labels_url"] == "/labels"


def test_classify_single_instance():
    """POST /classify returns a valid category for a standard BTS flight record."""
    payload = {"instances": [VALID_FLIGHT]}
    response = client.post("/classify", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert "classifications" in data
    assert len(data["classifications"]) == 1
    assert data["classifications"][0] in VALID_CATEGORIES


def test_classify_batch_order_preservation():
    """POST /classify must preserve the exact 1:1 order of input instances."""
    batch = [
        # Morning flight (expected on_time under baseline heuristic)
        {**VALID_FLIGHT, "CRS_DEP_TIME": 800, "DISTANCE": 500.0},
        # Evening rush flight (expected moderate_delay)
        {**VALID_FLIGHT, "CRS_DEP_TIME": 1830, "DISTANCE": 600.0},
        # Late night cross-country flight (expected severe_delay)
        {**VALID_FLIGHT, "CRS_DEP_TIME": 2215, "DISTANCE": 1800.0},
    ]

    response = client.post("/classify", json={"instances": batch})
    assert response.status_code == 200

    classifications = response.json().get("classifications", [])
    assert len(classifications) == len(batch)
    assert all(c in VALID_CATEGORIES for c in classifications)

    # Verify order under the baseline heuristic
    assert classifications[0] == "on_time"
    assert classifications[1] == "moderate_delay"
    assert classifications[2] == "severe_delay"


def test_classify_unseen_categorical_values():
    """The API must handle unseen airlines or airports gracefully without 500 crashes."""
    unseen_flight = {
        **VALID_FLIGHT,
        "OP_UNIQUE_CARRIER": "ZZ",  # Brand new fictional carrier
        "ORIGIN": "XYZ",            # Unknown airport
        "DEST": "ABC",              # Unknown destination
        "ORIGIN_STATE_ABR": "ZZ",
        "DEST_STATE_ABR": "ZZ",
    }

    response = client.post("/classify", json={"instances": [unseen_flight]})
    assert response.status_code == 200
    assert response.json()["classifications"][0] in VALID_CATEGORIES


def test_classify_date_format_compatibility():
    """The API must accept both ISO format ('2025-05-15') and BTS CSV format ('1/1/2022 12:00:00 AM')."""
    csv_formatted_flight = {
        **VALID_FLIGHT,
        "FL_DATE": "1/1/2022 12:00:00 AM",
    }

    response = client.post("/classify", json={"instances": [csv_formatted_flight]})
    assert response.status_code == 200
    assert response.json()["classifications"][0] in VALID_CATEGORIES


def test_classify_ignores_extra_bts_columns():
    """Extra raw BTS metadata columns (e.g. YEAR, TAIL_NUM) must be safely ignored."""
    flight_with_extra_metadata = {
        **VALID_FLIGHT,
        "YEAR": 2025,
        "TAIL_NUM": "N123AA",
        "OP_CARRIER_FL_NUM": 1042,
        "ORIGIN_CITY_NAME": "Dallas/Fort Worth, TX",
    }

    response = client.post("/classify", json={"instances": [flight_with_extra_metadata]})
    assert response.status_code == 200
    assert len(response.json()["classifications"]) == 1


def test_classify_missing_fields_returns_422():
    """Missing required flight features must return HTTP 422 with structured detail."""
    incomplete_flight = {
        "FL_DATE": "2025-05-15",
        "OP_UNIQUE_CARRIER": "AA",
        # Missing CRS_DEP_TIME, ORIGIN, DEST, etc.
    }

    response = client.post("/classify", json={"instances": [incomplete_flight]})
    assert response.status_code == 422
    data = response.json()
    assert data["error"] == "Request validation failed"
    assert "detail" in data
    assert len(data["detail"]) > 0


def test_classify_invalid_date_returns_422():
    """Malformed date strings must return HTTP 422 with descriptive error."""
    bad_date_flight = {
        **VALID_FLIGHT,
        "FL_DATE": "invalid-date-string",
    }

    response = client.post("/classify", json={"instances": [bad_date_flight]})
    assert response.status_code == 422
    data = response.json()
    assert data["error"] == "Request validation failed"


def test_classify_empty_instances_returns_422():
    """An empty instances array must fail validation with HTTP 422."""
    response = client.post("/classify", json={"instances": []})
    assert response.status_code == 422


# ---------------------------------------------------------------- Prediction source (model or fallback)


class _WorkingModel:
    """Stands in for a loaded model: always predicts class 1."""

    def predict(self, df):
        return [1] * len(df)


class _BrokenModel:
    """Stands in for a loaded model whose prediction fails."""

    def predict(self, df):
        raise RuntimeError("model blew up")


@pytest.fixture
def offline_predictor(tmp_path, monkeypatch):
    """A predictor with no MLflow and no local model, so it starts on the fallback heuristic."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MODEL_URI", raising=False)
    return api_model.FlightDelayPredictor(model_path=str(tmp_path / "no_model"))


def test_predict_with_source_without_model_is_fallback(offline_predictor):
    """With no model loaded, the heuristic answers and says so."""
    classes, sources = offline_predictor.predict_with_source([FlightInstance(**VALID_FLIGHT)])
    assert sources == ["fallback"]
    assert classes == ["on_time"]       # 09:30 departure under the heuristic


def test_predict_with_source_with_model_is_model(offline_predictor):
    """With a working model, the model answers and says so."""
    offline_predictor.model = _WorkingModel()
    classes, sources = offline_predictor.predict_with_source([FlightInstance(**VALID_FLIGHT)] * 2)
    assert sources == ["model", "model"]
    assert classes == ["moderate_delay", "moderate_delay"]


def test_predict_with_source_when_model_fails_is_fallback(offline_predictor):
    """If the loaded model fails, the heuristic answers, and the source says fallback, not model."""
    offline_predictor.model = _BrokenModel()
    classes, sources = offline_predictor.predict_with_source([FlightInstance(**VALID_FLIGHT)])
    assert sources == ["fallback"]
    assert classes == ["on_time"]


class _RecordingModel(_WorkingModel):
    """A working model that keeps the DataFrame it was given."""

    def predict(self, df):
        self.seen = df
        return super().predict(df)


def test_only_the_flight_with_a_missing_feature_falls_back(offline_predictor):
    """One null in a batch sends that flight to the heuristic; the others still go to the model."""
    offline_predictor.model = _RecordingModel()
    batch = [FlightInstance(**VALID_FLIGHT), FlightInstance(**{**VALID_FLIGHT, "DISTANCE": None}),
             FlightInstance(**VALID_FLIGHT)]

    classes, sources = offline_predictor.predict_with_source(batch)

    assert sources == ["model", "fallback", "model"]
    assert classes == ["moderate_delay", "on_time", "moderate_delay"]
    assert len(offline_predictor.model.seen) == 2           # the model never sees the null


def test_whole_numbers_reach_the_model_as_int64(offline_predictor):
    """The model's input schema wants int64 for whole numbers: float64 makes MLflow refuse the batch."""
    offline_predictor.model = _RecordingModel()
    offline_predictor.predict_with_source([FlightInstance(**VALID_FLIGHT)])

    dtypes = offline_predictor.model.seen.dtypes
    assert all(dtypes[col] == "int64" for col in api_model.INT_COLUMNS)
    assert all(dtypes[col] == "float64" for col in api_model.FLOAT_COLUMNS)


def test_mlflow_model_saved_like_training_answers(tmp_path, monkeypatch):
    """End to end with a real MLflow model whose input schema comes from training's input_example.

    The fake models above accept any DataFrame; MLflow checks every column type. A type the
    API sends that differs from training makes MLflow refuse the batch, the API fall back,
    and the client still get HTTP 200, so only the source shows it.
    """
    import mlflow
    from mlflow.models import infer_signature

    from src.training.train import input_example

    # One flight typed as src/training/dataset.py reads the CSVs, then as training logs the example
    features = pd.DataFrame([FlightInstance(**VALID_FLIGHT).model_dump(exclude={"FL_DATE"})])
    for col in features.columns:
        if col in api_model.INT_COLUMNS:
            features[col] = features[col].astype("int16")
        elif col in api_model.FLOAT_COLUMNS:
            features[col] = features[col].astype("float32")
        else:
            features[col] = features[col].astype("category")
    example = input_example(features)

    class _AlwaysSevere(mlflow.pyfunc.PythonModel):
        def predict(self, context, model_input, params=None):
            return [2] * len(model_input)

    model_dir = tmp_path / "model"
    mlflow.pyfunc.save_model(str(model_dir), python_model=_AlwaysSevere(),
                             signature=infer_signature(example, [2]), input_example=example)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MODEL_URI", raising=False)
    predictor = api_model.FlightDelayPredictor(model_path=str(model_dir))
    assert predictor.is_loaded()

    batch = [FlightInstance(**VALID_FLIGHT), FlightInstance(**{**VALID_FLIGHT, "CRS_DEP_TIME": None})]
    classes, sources = predictor.predict_with_source(batch)

    assert sources == ["model", "fallback"]
    assert classes[0] == "severe_delay"


def test_predictor_handles_null_features(offline_predictor):
    flight = {
        **VALID_FLIGHT,
        "FL_DATE": None,
        "CRS_DEP_TIME": None,
        "CRS_ARR_TIME": None,
        "CRS_ELAPSED_TIME": None,
        "DISTANCE": None,
        "OP_UNIQUE_CARRIER": None,
        "ORIGIN": None,
        "DEST": None,
    }

    classes, sources = offline_predictor.predict_with_source([FlightInstance(**flight)])

    assert sources == ["fallback"]
    assert classes == ["on_time"]


def test_classify_accepts_null_pre_departure_fields(offline_predictor, monkeypatch, log_dir):
    monkeypatch.setattr(api_main, "predictor", offline_predictor)
    flight = {
        **VALID_FLIGHT,
        "FL_DATE": None,
        "CRS_DEP_TIME": None,
        "CRS_ARR_TIME": None,
        "CRS_ELAPSED_TIME": None,
        "DISTANCE": None,
        "OP_UNIQUE_CARRIER": None,
        "ORIGIN": None,
        "DEST": None,
        "TAIL_NUM": None,
    }

    response = client.post(
        "/classify",
        json={"request_id": "nullable-flight", "mode": "live", "instances": [flight]},
    )

    assert response.status_code == 200
    assert response.json()["classifications"] == ["on_time"]
    assert read_log(log_dir, "predictions")[0]["record"]["TAIL_NUM"] is None


# ---------------------------------------------------------------- Prediction log (D-013)


def read_log(folder, kind):
    """All lines of one kind written in the folder (the file name carries the day and process id)."""
    return [json.loads(line) for path in folder.glob(f"{kind}-*.jsonl") for line in path.read_text().splitlines()]


def test_classify_logs_one_line_per_flight(log_dir):
    """Each flight served gets a log line with the same prediction the client received."""
    batch = [{**VALID_FLIGHT, "CRS_DEP_TIME": 800}, {**VALID_FLIGHT, "CRS_DEP_TIME": 1830}]
    response = client.post("/classify", json={"instances": batch})

    lines = read_log(log_dir, "predictions")
    assert [line["prediction"] for line in lines] == response.json()["classifications"]
    assert [line["index"] for line in lines] == [0, 1]
    assert all(line["source"] == "fallback" for line in lines)      # no model loaded in these tests


def test_classify_log_keeps_columns_outside_the_schema(log_dir):
    """The flight number is dropped by the schema but kept in the log, for the join with the labels."""
    client.post("/classify", json={"instances": [{**VALID_FLIGHT, "OP_CARRIER_FL_NUM": 1234}]})

    assert read_log(log_dir, "predictions")[0]["record"]["OP_CARRIER_FL_NUM"] == 1234


def test_classify_request_id_header_matches_log(log_dir):
    """The X-Request-ID header points to the log lines of that request."""
    response = client.post("/classify", json={"instances": [VALID_FLIGHT]})

    assert read_log(log_dir, "predictions")[0]["request_id"] == response.headers["X-Request-ID"]


def test_classify_uses_leaderboard_request_id_and_separates_sandbox(log_dir):
    request_id = "leaderboard-request-1"
    response = client.post(
        "/classify",
        json={"request_id": request_id, "mode": "sandbox", "instances": [VALID_FLIGHT]},
    )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == request_id
    line = read_log(log_dir, "predictions")[0]
    assert line["request_id"] == request_id
    assert line["mode"] == "sandbox"
    assert list(log_dir.glob("predictions-sandbox-*.jsonl"))
    assert not list(log_dir.glob("predictions-live-*.jsonl"))


def test_rejected_request_is_logged_apart(log_dir):
    """A request that fails validation is logged in the rejected file, with its errors."""
    response = client.post("/classify", json={"instances": [{"FL_DATE": "2025-05-15"}]})
    assert response.status_code == 422

    rejected = read_log(log_dir, "rejected")
    assert len(rejected) == 1
    assert rejected[0]["request_id"] == response.headers["X-Request-ID"]
    assert "CRS_DEP_TIME" in json.dumps(rejected[0]["errors"])
    assert read_log(log_dir, "predictions") == []


def test_rejected_request_preserves_leaderboard_metadata(log_dir):
    request_id = "invalid-sandbox-request"
    response = client.post(
        "/classify",
        json={
            "request_id": request_id,
            "mode": "sandbox",
            "instances": [{"FL_DATE": "2025-05-15"}],
        },
    )

    assert response.status_code == 422
    assert response.headers["X-Request-ID"] == request_id
    rejected = read_log(log_dir, "rejected")
    assert rejected[0]["request_id"] == request_id
    assert rejected[0]["mode"] == "sandbox"
    assert list(log_dir.glob("rejected-sandbox-*.jsonl"))


def test_labels_are_persisted_by_request_id_mode_and_index(log_dir):
    request_id = "leaderboard-request-2"
    payload = {
        "request_id": request_id,
        "mode": "sandbox",
        "labels": ["on_time", "severe_delay"],
        "outcomes": [
            {"ARR_DELAY": -5.0, "DEP_DELAY": 0.0},
            {"ARR_DELAY": 75.0, "CARRIER_DELAY": None},
        ],
    }

    response = client.post("/labels", json=payload)

    assert response.status_code == 200
    assert response.json() == {"status": "received"}
    lines = read_log(log_dir, "labels")
    assert [line["request_id"] for line in lines] == [request_id, request_id]
    assert [line["mode"] for line in lines] == ["sandbox", "sandbox"]
    assert [line["index"] for line in lines] == [0, 1]
    assert [line["label"] for line in lines] == payload["labels"]
    assert [line["outcome"] for line in lines] == payload["outcomes"]
    assert list(log_dir.glob("labels-sandbox-*.jsonl"))
    assert not list(log_dir.glob("labels-live-*.jsonl"))


def test_labels_with_mismatched_counts_are_rejected(log_dir):
    response = client.post(
        "/labels",
        json={
            "request_id": "mismatched-labels",
            "mode": "live",
            "labels": ["on_time"],
            "outcomes": [{}, {}],
        },
    )

    assert response.status_code == 422
    assert read_log(log_dir, "labels") == []


def test_labels_return_retryable_error_when_persistence_fails(tmp_path, monkeypatch):
    not_a_folder = tmp_path / "a_file"
    not_a_folder.write_text("in the way")
    monkeypatch.setattr(api_main, "prediction_log", PredictionLog(not_a_folder))
    payload = {
        "request_id": "labels-retry",
        "mode": "live",
        "labels": ["on_time"],
        "outcomes": [{"ARR_DELAY": 2.0}],
    }

    response = client.post("/labels", json=payload)

    assert response.status_code == 503


def test_classify_still_answers_when_log_cannot_be_written(tmp_path, monkeypatch):
    """A broken log folder costs the log line, never the prediction."""
    not_a_folder = tmp_path / "a_file"
    not_a_folder.write_text("in the way")
    broken_log = PredictionLog(not_a_folder)
    monkeypatch.setattr(api_main, "prediction_log", broken_log)

    response = client.post("/classify", json={"instances": [VALID_FLIGHT]})

    assert response.status_code == 200
    assert response.json()["classifications"][0] in VALID_CATEGORIES
    assert broken_log.failures == 1


# ---------------------------------------------------------------- MLflow serving integration


@pytest.fixture
def isolated_mlflow_registry(tmp_path, monkeypatch):
    """Registers a trained LightGBM pipeline as v1 (@challenger) in an isolated SQLite MLflow store."""
    mlflow = pytest.importorskip("mlflow")
    pytest.importorskip("lightgbm")
    from src.training import dataset, tracking, train
    from src.training.models import build_pipeline, fit_params, get_spec

    tracking_uri = f"sqlite:///{tmp_path}/mlflow.db"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.delenv("MODEL_URI", raising=False)
    monkeypatch.delenv("MODEL_ALIAS", raising=False)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "no_local_model"))
    mlflow.set_tracking_uri(tracking_uri)

    features = [
        "CRS_DEP_TIME",
        "CRS_ARR_TIME",
        "CRS_ELAPSED_TIME",
        "DISTANCE",
        "OP_UNIQUE_CARRIER",
        "ORIGIN",
        "DEST",
        "ORIGIN_STATE_ABR",
        "DEST_STATE_ABR",
        "MONTH",
        "DAY_OF_WEEK",
        "DAY_OF_MONTH",
    ]
    groups = dataset.feature_groups(features)
    X = pd.DataFrame({
        "CRS_DEP_TIME": pd.Series([800, 1200, 1800, 2200, 700, 1600], dtype="int16"),
        "CRS_ARR_TIME": pd.Series([1000, 1400, 2000, 2350, 900, 1800], dtype="int16"),
        "CRS_ELAPSED_TIME": pd.Series([120, 120, 120, 110, 120, 120], dtype="float32"),
        "DISTANCE": pd.Series([500, 800, 1000, 1500, 450, 700], dtype="float32"),
        "OP_UNIQUE_CARRIER": pd.Categorical(["AA", "DL", "UA", "AA", "DL", "UA"]),
        "ORIGIN": pd.Categorical(["DFW", "ATL", "ORD", "DFW", "ATL", "ORD"]),
        "DEST": pd.Categorical(["ORD", "DFW", "ATL", "ATL", "ORD", "DFW"]),
        "ORIGIN_STATE_ABR": pd.Categorical(["TX", "GA", "IL", "TX", "GA", "IL"]),
        "DEST_STATE_ABR": pd.Categorical(["IL", "TX", "GA", "GA", "IL", "TX"]),
        "MONTH": pd.Series([5, 6, 7, 8, 9, 10], dtype="int16"),
        "DAY_OF_WEEK": pd.Series([1, 2, 3, 4, 5, 6], dtype="int16"),
        "DAY_OF_MONTH": pd.Series([10, 11, 12, 13, 14, 15], dtype="int16"),
    })
    y = pd.Series([
        "on_time",
        "moderate_delay",
        "severe_delay",
        "severe_delay",
        "on_time",
        "moderate_delay",
    ])
    pipeline = build_pipeline("lgbm", {"n_estimators": 5, "min_child_samples": 1}, 42, groups)
    pipeline.fit(X, y, **fit_params("lgbm", groups))

    with mlflow.start_run() as run:
        version = tracking.log_model(
            pipeline,
            train.input_example(X),
            get_spec("lgbm").skops_trusted_types,
        )
    tracking.set_challenger(str(version))           # as Holdout does once the version is tested

    yield mlflow, tracking_uri, str(version), run.info.run_id

    # Restore global singleton predictor to offline heuristic state after test
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MODEL_ALIAS", raising=False)
    monkeypatch.delenv("MODEL_URI", raising=False)
    monkeypatch.delenv("MODEL_PATH", raising=False)
    api_model.predictor.reload()


def test_api_falls_back_to_heuristic_when_champion_alias_missing(isolated_mlflow_registry):
    """If @champion has not been promoted yet, the API falls back cleanly instead of crashing."""
    api_model.predictor.reload()

    health = client.get("/health").json()
    assert health["status"] == "healthy"
    assert health["model_loaded"] is False
    assert health["model_source"] == "heuristic"
    assert health["model_version"] is None


def test_api_serves_mlflow_registry_model_by_alias(isolated_mlflow_registry, monkeypatch):
    """Staging (MODEL_ALIAS=challenger) and Production (MODEL_ALIAS=champion) load and serve from MLflow."""
    mlflow, _, expected_version, expected_run_id = isolated_mlflow_registry

    # Staging mode: load @challenger directly
    monkeypatch.setenv("MODEL_ALIAS", "challenger")
    api_model.predictor.reload()

    health = client.get("/health").json()
    assert health["model_loaded"] is True
    assert health["model_source"] == "models:/flight-delay@challenger"
    assert health["model_version"] == expected_version
    assert health["run_id"] == expected_run_id

    # Promote to @champion and verify Production default alias
    mlflow.MlflowClient().set_registered_model_alias("flight-delay", "champion", expected_version)
    monkeypatch.delenv("MODEL_ALIAS")
    api_model.predictor.reload()

    prod_health = client.get("/health").json()
    assert prod_health["model_loaded"] is True
    assert prod_health["model_source"] == "models:/flight-delay@champion"
    assert prod_health["model_version"] == expected_version

    # Predict batch including unseen airport/carrier and omitted optional state abbreviations
    flight_no_states = {
        k: v
        for k, v in VALID_FLIGHT.items()
        if k not in ("ORIGIN_STATE_ABR", "DEST_STATE_ABR")
    }
    unseen_flight = {**VALID_FLIGHT, "OP_UNIQUE_CARRIER": "ZZ", "ORIGIN": "BOS"}
    resp = client.post("/classify", json={"instances": [VALID_FLIGHT, flight_no_states, unseen_flight]})
    assert resp.status_code == 200
    preds = resp.json()["classifications"]
    assert len(preds) == 3
    assert all(p in VALID_CATEGORIES for p in preds)


def test_api_serves_exported_local_mlflow_directory(isolated_mlflow_registry, tmp_path, monkeypatch):
    """When VM2/VM3 mount an exported MLflow artifact folder without network access to VM1, serving works."""
    mlflow, _, expected_version, expected_run_id = isolated_mlflow_registry

    export_dir = tmp_path / "exported_model"
    downloaded = mlflow.artifacts.download_artifacts(
        artifact_uri="models:/flight-delay@challenger",
        dst_path=str(export_dir),
    )
    (Path(downloaded) / ".model_version").write_text(expected_version)

    # Disconnect from MLflow server completely and load purely from local MODEL_PATH
    monkeypatch.delenv("MLFLOW_TRACKING_URI")
    monkeypatch.setenv("MODEL_PATH", downloaded)
    api_model.predictor.reload()

    health = client.get("/health").json()
    assert health["model_loaded"] is True
    assert health["model_source"] == downloaded
    assert health["model_version"] == expected_version
    assert health["run_id"] == expected_run_id

    resp = client.post("/classify", json={"instances": [VALID_FLIGHT]})
    assert resp.status_code == 200
    assert resp.json()["classifications"][0] in VALID_CATEGORIES

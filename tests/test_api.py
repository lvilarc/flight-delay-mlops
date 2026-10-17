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

from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)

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

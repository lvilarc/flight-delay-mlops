import json
import uuid
from datetime import UTC, datetime

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.background import BackgroundTask

from src.api.metrics import ApiMetrics
from src.api.model import PredictionSource, predictor
from src.api.prediction_log import (
    PredictionLog,
    build_label_lines,
    build_prediction_lines,
    build_rejected_line,
)
from src.api.schemas import (
    DelayCategory,
    LabelsRequest,
    PredictRequest,
    PredictResponse,
)

app = FastAPI(
    title="Flight Delay Severity Prediction API",
    description=(
        "Production inference service for predicting flight arrival delay severity "
        "(on_time, moderate_delay, severe_delay) from raw BTS flight attributes."
    ),
    version="0.1.0",
)

# Records every flight served and every rejected request (D-013), in $PREDICTION_LOG_DIR
prediction_log = PredictionLog()

# Prometheus metrics on GET /metrics (D-017). The lambdas read the log and the model at each
# scrape, so a reloaded model or a replaced log is what gets reported.
metrics = ApiMetrics()
metrics.watch(
    log_failures=lambda: prediction_log.failures,
    model=lambda: {
        "model_version": predictor.model_version,
        "run_id": predictor.run_id,
        "source": predictor.model_source,
    },
)
app.middleware("http")(metrics.track)


def log_predictions(
    body: bytes,
    classifications: list[DelayCategory],
    *,
    sources: list[PredictionSource],
    request_id: str,
    mode: str,
    served_at: datetime,
    model_version: str | None,
    run_id: str | None,
) -> None:
    """Background task: one log line per flight, run after the response has been sent.

    The raw body is parsed here, off the response path, to keep the columns the schema drops.
    Nothing in here can reach the client: any failure is counted by prediction_log.
    """
    try:
        lines = build_prediction_lines(
            json.loads(body)["instances"],
            classifications,
            sources=sources,
            request_id=request_id,
            mode=mode,
            served_at=served_at,
            model_version=model_version,
            run_id=run_id,
        )
    except Exception:  # noqa: BLE001 - e.g. a bug of ours: count it, never raise
        prediction_log.record_failure(f"Could not build the log lines of request {request_id}")
        return
    prediction_log.append("predictions", lines, served_at, mode=mode)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Returns structured, meaningful error responses for invalid or malformed requests.

    The rejected body is also logged (D-013), after the response, to see what clients send
    that the API does not accept.
    """
    errors = []
    for err in exc.errors():
        loc = " -> ".join(str(p) for p in err.get("loc", []))
        errors.append({
            "field": loc,
            "message": err.get("msg"),
            "type": err.get("type"),
        })

    received_at = datetime.now(UTC)
    try:
        body = await request.body()         # already read by FastAPI to validate it, so cached
    except Exception:  # noqa: BLE001 - e.g. the client disconnected: log the errors without it
        body = b""
    request_id, mode = _request_metadata(body)
    rejected = build_rejected_line(
        body,
        errors,
        request_id=request_id,
        mode=mode,
        received_at=received_at,
    )

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={
            "error": "Request validation failed",
            "detail": errors,
        },
        headers={"X-Request-ID": request_id},
        background=BackgroundTask(
            prediction_log.append,
            "rejected",
            [rejected],
            received_at,
            mode=mode,
        ),
    )


def _request_metadata(body: bytes) -> tuple[str, str | None]:
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        payload = None
    if not isinstance(payload, dict):
        payload = {}

    request_id = payload.get("request_id")
    if not isinstance(request_id, str) or not request_id:
        request_id = uuid.uuid4().hex
    mode = payload.get("mode")
    if mode not in ("live", "sandbox"):
        mode = None
    return request_id, mode


@app.get("/health", status_code=status.HTTP_200_OK, tags=["System"])
async def health_check():
    """Health check endpoint indicating service availability and loaded model lineage."""
    return {
        "status": "healthy",
        "model_loaded": predictor.is_loaded(),
        "model_source": predictor.model_source,
        "model_version": predictor.model_version,
        "run_id": predictor.run_id,
    }


@app.post(
    "/classify",
    response_model=PredictResponse,
    status_code=status.HTTP_200_OK,
    tags=["Inference"],
    summary="Predict arrival delay severity for a batch of flights",
)
async def classify_flights(
    payload: PredictRequest,
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
) -> PredictResponse:
    """Classifies a batch of flight records into arrival delay severity categories.

    - **Input:** JSON object containing an `instances` array of raw BTS flight records.
    - **Output:** JSON object containing a `classifications` array with one predicted
      severity category per input record, strictly preserving the original order.
      The `X-Request-ID` response header identifies the request in the prediction log.
    """
    classifications, sources = predictor.predict_with_source(payload.instances)

    request_id = payload.request_id or uuid.uuid4().hex
    mode = payload.mode
    metrics.count_classified(mode, sources, classifications)
    response.headers["X-Request-ID"] = request_id
    background_tasks.add_task(
        log_predictions,
        await request.body(),
        classifications,
        sources=sources,
        request_id=request_id,
        mode=mode,
        served_at=datetime.now(UTC),
        model_version=predictor.model_version,      # read now: the model may be reloaded later
        run_id=predictor.run_id,
    )
    return PredictResponse(classifications=classifications)


@app.post(
    "/labels",
    status_code=status.HTTP_200_OK,
    tags=["Monitoring"],
    summary="Receive post-flight labels from the leaderboard",
)
async def receive_labels(payload: LabelsRequest) -> dict[str, str]:
    """Persist labels so they can be joined to predictions using request ID and flight index."""
    received_at = datetime.now(UTC)
    lines = build_label_lines(
        payload.labels,
        payload.outcomes,
        request_id=payload.request_id,
        mode=payload.mode,
        received_at=received_at,
    )
    if not prediction_log.append("labels", lines, received_at, mode=payload.mode):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not persist leaderboard labels; delivery may be retried",
        )
    metrics.count_labels(payload.mode, len(payload.labels))
    return {"status": "received"}


@app.get("/metrics", include_in_schema=False)
async def prometheus_metrics() -> Response:
    """Prometheus metrics of the service (src/api/metrics.py), scraped by Prometheus on VM3."""
    return metrics.response()


@app.get("/", tags=["System"])
async def root():
    """Root endpoint providing service metadata."""
    return {
        "service": "Flight Delay Severity Prediction API",
        "version": "0.1.0",
        "docs_url": "/docs",
        "health_url": "/health",
        "classify_url": "/classify",
        "labels_url": "/labels",
        "metrics_url": "/metrics",
    }

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.model import predictor
from src.api.schemas import PredictRequest, PredictResponse

app = FastAPI(
    title="Flight Delay Severity Prediction API",
    description=(
        "Production inference service for predicting flight arrival delay severity "
        "(on_time, moderate_delay, severe_delay) from raw BTS flight attributes."
    ),
    version="0.1.0",
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Returns structured, meaningful error responses for invalid or malformed requests."""
    errors = []
    for err in exc.errors():
        loc = " -> ".join(str(p) for p in err.get("loc", []))
        errors.append({
            "field": loc,
            "message": err.get("msg"),
            "type": err.get("type"),
        })

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={
            "error": "Request validation failed",
            "detail": errors,
        },
    )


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
async def classify_flights(payload: PredictRequest) -> PredictResponse:
    """Classifies a batch of flight records into arrival delay severity categories.

    - **Input:** JSON object containing an `instances` array of raw BTS flight records.
    - **Output:** JSON object containing a `classifications` array with one predicted
      severity category per input record, strictly preserving the original order.
    """
    classifications = predictor.predict(payload.instances)
    return PredictResponse(classifications=classifications)


@app.get("/", tags=["System"])
async def root():
    """Root endpoint providing service metadata."""
    return {
        "service": "Flight Delay Severity Prediction API",
        "version": "0.1.0",
        "docs_url": "/docs",
        "health_url": "/health",
        "classify_url": "/classify",
    }

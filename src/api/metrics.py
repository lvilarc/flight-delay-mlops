"""The API's Prometheus metrics, served on GET /metrics (D-017, service alerts).

They say how the service is doing right now; the monitoring job (src/monitoring/job.py) says how
the model is doing over a window of flight dates. All are named flight_api_*:

- requests_total{endpoint, status} and request_duration_seconds{endpoint}: every request, for the
  500 and 422 rates and the p95 latency;
- flights_total{mode, source}: flights answered, by the model or by the fallback heuristic;
- predictions_total{mode, prediction}: the classes predicted;
- labels_total{mode}: flight outcomes received from the leaderboard on /labels;
- log_write_failures_total: log lines lost (D-013), read from the prediction log when scraped;
- model_info{model_version, run_id, source}: the model being served, read when scraped.

`endpoint` is the route template (/classify), never the raw path, so requests to unknown URLs
all count as "other" instead of each creating a new series.

Counters only go up; Prometheus turns them into rates (e.g. rate(...[5m])). They start again
from 0 when the API restarts, which Prometheus handles.
"""

import time
from collections.abc import Awaitable, Callable, Iterator

from fastapi import Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    CollectorRegistry,
    Counter,
    Histogram,
    disable_created_metrics,
    generate_latest,
)
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily, Metric
from prometheus_client.registry import Collector

OTHER_ENDPOINT = "other"

# No extra *_created series (when each counter was first used): Prometheus does not need them
disable_created_metrics()


class ApiMetrics:
    """The counters and histogram the API updates while it answers."""

    def __init__(self, registry: CollectorRegistry = REGISTRY):
        self.registry = registry
        self.requests = Counter(
            "flight_api_requests", "HTTP requests answered", ["endpoint", "status"], registry=registry)
        self.duration = Histogram(
            "flight_api_request_duration_seconds", "Time to answer a request", ["endpoint"], registry=registry)
        self.flights = Counter(
            "flight_api_flights", "Flights classified, by who answered them", ["mode", "source"], registry=registry)
        self.predictions = Counter(
            "flight_api_predictions", "Classes predicted", ["mode", "prediction"], registry=registry)
        self.labels = Counter(
            "flight_api_labels", "Flight outcomes received on /labels", ["mode"], registry=registry)
        self._start_at_zero()

    def _start_at_zero(self) -> None:
        """Publish the series the alerts watch at 0 from the start.

        A labelled counter only appears the first time it is incremented, already at 1, and
        Prometheus sees no increase in a series it never saw before: the first 500, 422 or fallback
        answer after each restart would never fire its alert (alert_rules.yml).
        """
        for endpoint, status in (("/classify", "500"), ("/classify", "422"), ("/labels", "500"), ("/labels", "503")):
            self.requests.labels(endpoint, status)
        for mode in ("live", "sandbox"):
            for source in ("model", "fallback"):
                self.flights.labels(mode, source)
            for prediction in ("on_time", "moderate_delay", "severe_delay"):
                self.predictions.labels(mode, prediction)
            self.labels.labels(mode)

    def watch(self, log_failures: Callable[[], int], model: Callable[[], dict[str, str | None]]) -> None:
        """Also publish the values the API already keeps: read at each scrape, so they are never stale."""
        self.registry.register(_StateCollector(log_failures, model))

    def count_classified(self, mode: str, sources: list[str], predictions: list[str]) -> None:
        for source in sources:
            self.flights.labels(mode, source).inc()
        for prediction in predictions:
            self.predictions.labels(mode, prediction).inc()

    def count_labels(self, mode: str, n: int) -> None:
        self.labels.labels(mode).inc(n)

    async def track(self, request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        """HTTP middleware: count and time every request, including the ones that fail."""
        start = time.perf_counter()
        status = 500                        # if the handler raises, the client gets a 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            endpoint = _endpoint(request)
            self.requests.labels(endpoint, str(status)).inc()
            self.duration.labels(endpoint).observe(time.perf_counter() - start)

    def response(self) -> Response:
        """The body of GET /metrics."""
        return Response(generate_latest(self.registry), media_type=CONTENT_TYPE_LATEST)


def _endpoint(request: Request) -> str:
    """The route template the request matched (set by FastAPI while routing), else "other"."""
    route = request.scope.get("route")
    return getattr(route, "path", OTHER_ENDPOINT)


class _StateCollector(Collector):
    def __init__(self, log_failures: Callable[[], int], model: Callable[[], dict[str, str | None]]):
        self._log_failures = log_failures
        self._model = model

    def collect(self) -> Iterator[Metric]:
        failures = CounterMetricFamily(
            "flight_api_log_write_failures", "Prediction log lines lost (D-013)")
        failures.add_metric([], self._log_failures())
        yield failures

        info = GaugeMetricFamily(
            "flight_api_model_info", "The model being served (always 1)",
            labels=["model_version", "run_id", "source"])
        model = self._model()
        info.add_metric([model.get(k) or "" for k in ("model_version", "run_id", "source")], 1)
        yield info

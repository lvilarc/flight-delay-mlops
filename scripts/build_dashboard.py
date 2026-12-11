"""Build the Grafana dashboard: writes deploy/app/grafana/dashboards/flight-delay-monitoring.json.

Grafana only reads the JSON. This file is where the dashboard is edited: change it, run it, and
commit both (tests/test_dashboard.py fails when they differ).

    uv run python scripts/build_dashboard.py

Reading order, top to bottom: is everything all right (status strip, active alerts), is the model
right (live scores against the test and against always answering on_time), is the service healthy,
is the machine healthy. Drift, subgroups and the monitoring job itself are collapsed rows, opened
to investigate.

Colour: numbers are neutral unless they call for action. Blue is the live model, grey the
reference it is compared with; green, amber and red are only used for states.
"""

import json
from pathlib import Path
from typing import Any

OUTPUT = Path(__file__).resolve().parent.parent / "deploy/app/grafana/dashboards/flight-delay-monitoring.json"
Panel = dict[str, Any]
SOURCE = {"type": "prometheus", "uid": "prometheus"}

INK, GREY = "#efefef", "#9c9c9c"
BLUE, AQUA, ORANGE = "#338ced", "#00a888", "#e76624"      # series, distinguishable by colour-blind readers
GOOD, WARN, BAD = "#0aac23", "#fbb315", "#dc3c3d"         # states only
GOOD_FILL, WARN_FILL = "#17602a", "#8a6100"               # the same, calm enough to fill a box

# What each alert of alert_rules.yml means, in plain words (ALERTS carries only the rule's name)
ALERT_TEXT = {
    "ApiDown": "API is not answering",
    "ApiServerErrors": "API returned server errors (5xx)",
    "ApiFallbackAnswers": "Live flights answered by the fallback, not the model",
    "PredictionLogFailures": "Prediction log lines were lost",
    "ApiRejectedRequests": "Requests rejected as invalid (422)",
    "ApiHighLatency": "API is slow (p95 above 2.5 s)",
    "NoLiveTraffic": "No live flights for 3 hours",
    "DiskAlmostFull": "Disk above 85%",
    "MemoryAlmostFull": "Memory above 90%",
    "SystemMetricsDown": "No CPU, memory or disk metrics",
    "MonitorDown": "Monitoring job is not answering",
    "MonitorRoundFailing": "Monitoring rounds are failing or late",
    "ModelVersionMismatch": "Monitoring files belong to another model version",
    "FeatureDrift": "Input data drifted from training",
    "PredictionDrift": "Predicted classes drifted from the test period",
    "UnseenValues": "Values never seen in training",
    "PerformanceBelowBaseline": "Macro-F1 dropped below its test score",
    "SubgroupBelowBaseline": "Airline or airport dropped below its own test score",
}
CLASS_TEXT = {"on_time": "On time", "moderate_delay": "Moderate delay", "severe_delay": "Severe delay"}
CLASS_COLOR = {"on_time": BLUE, "moderate_delay": AQUA, "severe_delay": ORANGE}

ROOT_DISK = '{mountpoint="/", fstype!="rootfs"}'
CPU = '100 * (1 - avg(rate(node_cpu_seconds_total{mode="idle"}[5m])))'
MEMORY = "100 * (1 - max(node_memory_MemAvailable_bytes) / max(node_memory_MemTotal_bytes))"
DISK = f"100 * (1 - max(node_filesystem_avail_bytes{ROOT_DISK}) / max(node_filesystem_size_bytes{ROOT_DISK}))"
REQUESTS = 'flight_api_requests_total{endpoint=~"/classify|/labels"'


def query(expr: str, name: str = "", ref: str = "A", instant: bool = True, table: bool = False) -> dict[str, Any]:
    """One Prometheus query: its latest value (instant) or its history."""
    target = {"datasource": SOURCE, "expr": expr, "legendFormat": name, "refId": ref,
              "instant": instant, "range": not instant}
    return target | ({"format": "table"} if table else {})


def queries(series: dict[str, str], **options: bool) -> list[dict[str, Any]]:
    """One query per name -> expression."""
    return [query(expr, name, chr(65 + i), **options) for i, (name, expr) in enumerate(series.items())]


def steps(*limits: tuple[str, float | None]) -> dict[str, Any]:
    """Colour limits: (colour, from this value); the first starts at None."""
    return {"mode": "absolute", "steps": [{"color": color, "value": value} for color, value in limits]}


def override(field: str, **properties: Any) -> dict[str, Any]:
    """Settings for one named field; `__` in a name stands for a dot (custom__width -> custom.width)."""
    return {"matcher": {"id": "byName", "options": field},
            "properties": [{"id": key.replace("__", "."), "value": value} for key, value in properties.items()]}


def fixed(color: str) -> dict[str, str]:
    """A series that always keeps this colour."""
    return {"mode": "fixed", "fixedColor": color}


def panel(kind: str, title: str, description: str, targets: list[dict[str, Any]], defaults: dict[str, Any],
          options: dict[str, Any], overrides: list[dict[str, Any]] | None = None,
          transformations: list[dict[str, Any]] | None = None) -> Panel:
    """A panel; its id and position are set by layout()."""
    return {"type": kind, "title": title, "description": description, "datasource": SOURCE, "targets": targets,
            "fieldConfig": {"defaults": defaults, "overrides": overrides or []}, "options": options,
            "transformations": transformations or []}


def stat(title: str, series: dict[str, str], description: str = "", unit: str = "none", decimals: int | None = None,
         limits: dict[str, Any] | None = None, overrides: list[dict[str, Any]] | None = None,
         mappings: list[dict[str, Any]] | None = None, size: int = 26, filled: bool = False) -> Panel:
    """One number, or several side by side with their names."""
    defaults: dict[str, Any] = {"unit": unit, "thresholds": limits or steps((INK, None)),
                                "color": {"mode": "thresholds"}, "mappings": mappings or [], "noValue": "–"}
    if decimals is not None:
        defaults["decimals"] = decimals
    several = len(series) > 1
    return panel("stat", title, description, queries(series), defaults, {
        "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
        "textMode": "value_and_name" if several else "value", "colorMode": "background_solid" if filled else "value",
        "graphMode": "none", "justifyMode": "center" if filled else "auto", "orientation": "vertical",
        "text": {"titleSize": 12, "valueSize": size}, "wideLayout": False}, overrides)


def lines(title: str, series: dict[str, str], colors: dict[str, str], description: str = "", unit: str = "none",
          extra: dict[str, Any] | None = None, overrides: list[dict[str, Any]] | None = None,
          fill: int = 0, stacked: bool = False) -> Panel:
    """A history, one line per series."""
    custom = {"lineWidth": 2, "fillOpacity": fill, "showPoints": "never", "spanNulls": 600_000,
              "axisBorderShow": False, "axisWidth": 64, "stacking": {"mode": "normal" if stacked else "none", "group": "A"}}
    return panel("timeseries", title, description, queries(series, instant=False),
                 {"unit": unit, "custom": custom, "noValue": "–", **(extra or {})},
                 {"legend": {"displayMode": "list", "placement": "bottom", "calcs": [], "showLegend": True},
                  "tooltip": {"mode": "multi", "sort": "desc"}},
                 [*(override(name, color=fixed(color)) for name, color in colors.items()), *(overrides or [])])


DASHED = {"custom__lineStyle": {"fill": "dash", "dash": [6, 6]}, "custom__lineWidth": 1}


def table(title: str, columns: dict[str, str], keys: dict[str, str], description: str = "", sort: str = "",
          newest_first: bool = True, overrides: list[dict[str, Any]] | None = None, empty: str = "–") -> Panel:
    """Queries merged into one table: a row per combination of the `keys` labels, a column per query."""
    order = [*keys, *(f"Value #{chr(65 + i)}" if len(columns) > 1 else "Value" for i in range(len(columns)))]
    transformations: list[dict[str, Any]] = [
        {"id": "merge", "options": {}},
        {"id": "organize", "options": {
            "excludeByName": {"Time": True}, "indexByName": {name: i for i, name in enumerate(order)},
            "renameByName": dict(zip(order, [*keys.values(), *columns], strict=True))}}]
    if sort:
        transformations.append({"id": "sortBy", "options": {"sort": [{"field": sort, "desc": newest_first}]}})
    return panel("table", title, description, queries(columns, table=True),
                 {"custom": {"align": "right", "cellOptions": {"type": "auto"}, "filterable": False, "minWidth": 80}, "noValue": empty},
                 {"showHeader": True, "cellHeight": "sm", "footer": {"show": False}},
                 [*(override(name, custom__align="left") for name in keys.values()), *(overrides or [])], transformations)


def bars(title: str, series: dict[str, str], colors: dict[str, str], description: str = "", unit: str = "none",
         key: str = "date", horizontal: bool = False, extra: dict[str, Any] | None = None) -> Panel:
    """Bars per value of the `key` label, the latest values only; one bar per query side by side."""
    names = list(series)
    values = [f"Value #{chr(65 + i)}" if len(names) > 1 else "Value" for i in range(len(names))]
    return panel("barchart", title, description, queries(series, table=True),
                 {"unit": unit, "noValue": "–", "color": fixed(BLUE), "min": 0,
                  "custom": {"fillOpacity": 100, "lineWidth": 0, "axisBorderShow": False,
                             **({} if horizontal else {"axisWidth": 56})}, **(extra or {})},
                 {"orientation": "horizontal" if horizontal else "vertical", "xField": key, "barWidth": 0.85 if len(names) > 1 or horizontal else 0.4,
                  "groupWidth": 0.6, "barRadius": 0.15, "showValue": "never", "xTickLabelRotation": 0,
                  "legend": {"displayMode": "list", "placement": "bottom", "showLegend": len(names) > 1},
                  "tooltip": {"mode": "multi", "sort": "none"}},
                 [override(name, color=fixed(color)) for name, color in colors.items()],
                 [{"id": "merge", "options": {}},
                  {"id": "organize", "options": {"excludeByName": {"Time": True},
                                                 "renameByName": dict(zip(values, names, strict=True))}},
                  {"id": "sortBy", "options": {"sort": [{"field": key, "desc": False}]}}])


def with_line(chart: Panel, expr: str) -> Panel:
    """The bar chart with a dashed horizontal line at the value of `expr`, one number for every bar.

    Grafana draws it as a threshold: the query's value is turned into the limit before the bars are drawn.
    """
    chart["targets"].append(query(expr, ref="Line", table=True))
    chart["fieldConfig"]["defaults"]["custom"]["thresholdsStyle"] = {"mode": "dashed"}
    chart["transformations"].insert(0, {"id": "configFromData", "options": {
        "configRefId": "Line", "mappings": [{"fieldName": "Value #Line", "handlerKey": "threshold1", "reducerId": "lastNotNull",
                                             "handlerArguments": {"threshold": {"color": INK}}}]}})
    names = chart["transformations"][2]["options"]["renameByName"]
    names["Value #A"] = names.pop("Value")                  # with a second query Grafana numbers the columns
    return chart


# ---------------------------------------------------------------- expressions used more than once

def live(metric: str) -> str:
    """A metric of the served model on the performance window."""
    return f'max(flight_monitor_performance{{metric="{metric}"}})'


def test(metric: str) -> str:
    """The same metric on the test period."""
    return f'max(flight_monitor_baseline{{metric="{metric}"}})'


def by_date(gauge: str) -> str:
    """A gauge per flight date, only for the dates the model in production answered.

    The job publishes every version in the logs; an older one has no place next to this model's test.
    """
    served = 'count_values("model_version", flight_monitor_files_model_version)'
    return f"max by (flight_date) ({gauge} and on (model_version) {served})"


def daily(metric: str) -> str:
    """A metric of the model in production per flight date."""
    return by_date(f'flight_monitor_daily_performance{{metric="{metric}"}}')


def daily_bar(expr: str) -> str:
    """The same, keyed by a short label for a chart axis: '02-27'."""
    return f'max by (date) (label_replace({expr}, "date", "$1", "flight_date", "[0-9]+-(.*)"))'


def per_class(gauge: str, measure: str) -> str:
    """F1, recall or precision of the three classes, keyed by class."""
    return f'max by (class) (label_replace({gauge}{{metric=~"{measure}_.*"}}, "class", "$1", "metric", "{measure}_(.*)"))'


def firing(severity: str) -> str:
    """How many alerts of this severity are firing."""
    return f'(count(ALERTS{{alertstate="firing", severity="{severity}"}}) or vector(0))'


def texts(mapping: dict[str, str]) -> list[dict[str, Any]]:
    """Show a readable text in place of a raw value."""
    return [{"type": "value", "options": {raw: {"text": text, "index": i} for i, (raw, text) in enumerate(mapping.items())}}]


# ---------------------------------------------------------------- the sections

def overview() -> list[tuple[Panel, int, int]]:
    """Is everything all right? One state, six service numbers, and the alerts in plain words."""
    states = [{"type": "value", "options": {
        "0": {"text": "HEALTHY", "color": GOOD_FILL, "index": 0}, "1": {"text": "WARNING", "color": WARN_FILL, "index": 1},
        "2": {"text": "CRITICAL", "color": BAD, "index": 2}}}]
    severity = [{"type": "value", "options": {"critical": {"text": "● Critical", "color": BAD, "index": 0},
                                              "warning": {"text": "▲ Warning", "color": WARN, "index": 1}}}]
    alerts = ('max by (severity, alertname, detail) (label_join(ALERTS_FOR_STATE * ignoring(alertstate) '
              'ALERTS{alertstate="firing"} * 1000, "detail", " ", "feature", "endpoint", "group", "value"))')
    return [
        (stat("Status", {"": f'clamp_max(2 * {firing("critical")} + clamp_max({firing("warning")}, 1), 2)'},
              "Critical or warning while an alert of that level is firing.", mappings=states, filled=True, size=28), 5, 4),
        (stat("Model", {"": "max(flight_monitor_files_model_version)"},
              "Version in production, as registered in MLflow.", unit="prefix:v", decimals=0), 3, 4),
        (stat("Availability, 24 h", {"": '100 * avg(avg_over_time(up{job="api"}[24h]))'},
              "Share of Prometheus checks the API answered.", "percent", 2,
              steps((BAD, None), (WARN, 99), (INK, 99.9))), 4, 4),
        (stat("Flights, 24 h", {"": 'sum(increase(flight_api_flights_total{mode="live"}[24h])) or vector(0)'},
              "Live flights only, not the tests of a deploy.", "short", 1), 3, 4),
        (stat("Error rate, 24 h", {"": f'100 * sum(increase({REQUESTS}, status=~"[45].."}}[24h])) '
                                       f'/ (sum(increase({REQUESTS}}}[24h])) > 0) or vector(0)'},
              "Share of the requests to /classify and /labels answered with a 4xx or 5xx.", "percent", 2,
              steps((INK, None), (BAD, 0.01))), 3, 4),
        (stat("Latency p95", {"": 'histogram_quantile(0.95, sum by (le) (rate('
                                  'flight_api_request_duration_seconds_bucket{endpoint="/classify"}[1h])))'},
              "Time to answer a /classify request of 1,000 flights, last hour.", "s", 1,
              steps((INK, None), (WARN, 2.5))), 3, 4),
        (stat("Fallback, 24 h",
              {"": 'sum(increase(flight_api_flights_total{mode="live", source="fallback"}[24h])) or vector(0)'},
              "Live flights answered by the fallback rule because the model failed. Expected: 0.", "none", 0,
              steps((INK, None), (BAD, 1))), 3, 4),
        (table("Active alerts", {"Since": alerts}, {"severity": "Severity", "alertname": "Alert", "detail": "Detail"},
               "What is firing now. The rules and what to do for each are in alert_rules.yml.", "Severity", False,
               [override("Severity", mappings=severity, custom__cellOptions={"type": "color-text"}, custom__width=130),
                override("Alert", mappings=texts(ALERT_TEXT)),
                override("Detail", custom__width=420),
                override("Since", unit="dateTimeFromNow", custom__width=170)], "No active alerts"), 24, 5),
    ]


def model() -> list[tuple[Panel, int, int]]:
    """Is the model right? Live scores against its test and against always answering on_time."""
    against_test = steps((BAD, None), (WARN, -0.05), (INK, -0.03))
    share = {"unit": "percentunit", "decimals": 1}
    score = {"decimals": 3}
    reference = {"color": fixed(GREY)}
    return [
        (stat("Macro-F1, last 7 dates",
              {"Live": live("macro_f1"), "Test": test("macro_f1"), "Live − test": f'{live("macro_f1")} - {test("macro_f1")}'},
              "The average F1 of the three classes: the team's main metric. The difference turns amber below -0.03 "
              "and red below -0.05, the limits of the alerts.", decimals=3, size=30,
              overrides=[override("Test", **reference), override("Live − test", thresholds=against_test)]), 9, 4),
        (stat("Accuracy, last 7 dates",
              {"Live": live("accuracy"), "Test": test("accuracy"), "Always “on time”": live("on_time_share")},
              "The last number is the accuracy of answering on time for every flight: a useful model has to add "
              "something to it, in accuracy or in macro-F1.", "percentunit", 1, size=30,
              overrides=[override("Test", **reference), override("Always “on time”", **reference)]), 9, 4),
        (stat("Evidence", {"Flight dates": 'max(flight_monitor_window_dates{window="performance"})',
                           "Flights scored": 'max(flight_monitor_window_flights{window="performance"})'},
              "What the live scores are based on. The alerts wait for 7 flight dates; a new model starts again from 0.",
              "none", 0, size=30, overrides=[override("Flights scored", unit="short", decimals=1)]), 6, 4),
        (with_line(bars("Macro-F1 by flight date (dashed line: whole test period)", {"Live": daily_bar(daily("macro_f1"))},
                        {"Live": BLUE}, "The flight dates answered by the model in production. The line is its score "
                        "over the whole test period, one number for every date: not the same date in the test.",
                        extra={"decimals": 3}), test("macro_f1")), 12, 8),
        (bars("Accuracy by flight date", {"Live": daily_bar(daily("accuracy")),
                                          "Always “on time”": daily_bar(daily("on_time_share"))},
              {"Live": BLUE, "Always “on time”": "#5c5c5c"}, "On days with many delays both go down. The model adds "
              "accuracy only where its bar is the taller one.", "percentunit", extra={"decimals": 1, "max": 1}), 12, 8),
        (table("Scores by flight date", {
            "Flights scored": by_date("flight_monitor_daily_flights"),
            "Labels received": daily("labelled_share"), "Macro-F1": daily("macro_f1"), "Accuracy": daily("accuracy"),
            "vs always “on time”": f'{daily("accuracy")} - {daily("on_time_share")}',
            "Recall on time": daily("recall_on_time"), "Recall moderate": daily("recall_moderate_delay"),
            "Recall severe": daily("recall_severe_delay")},
            {"flight_date": "Flight date"},
            "Newest first. Labels arrive up to 10 hours after the prediction; a date with fewer than 95% of them is "
            "shown here but not yet counted in the scores above.", "Flight date", True,
            [override("Flights scored", unit="none", decimals=0),
             override("Labels received", **share, thresholds=steps((WARN, None), (INK, 0.95)),
                      color={"mode": "thresholds"}, custom__cellOptions={"type": "color-text"}),
             override("Macro-F1", **score), override("Accuracy", **share), override("vs always “on time”", unit="percentunit", decimals=2),
             *(override(f"Recall {name}", **share) for name in ("on time", "moderate", "severe"))]), 24, 10),
        (table("By class: live and test", {
            f"{name} {side}": per_class(gauge, measure)
            for name, measure in (("F1", "f1"), ("Recall", "recall"), ("Precision", "precision"))
            for side, gauge in (("live", "flight_monitor_performance"), ("test", "flight_monitor_baseline"))},
            {"class": "Class"}, "Recall: of the flights of this class, how many the model found. Precision: of the times "
            "it answered this class, how often it was right. F1 combines both.", overrides=[
                override("Class", mappings=texts(CLASS_TEXT), custom__width=150),
                *(override(f"{name} {side}", **score, **({"color": fixed(GREY), "custom__cellOptions": {"type": "color-text"}}
                                                         if side == "test" else {}))
                  for name in ("F1", "Recall", "Precision") for side in ("live", "test"))], sort="F1 test"), 14, 6),
        (lines("Macro-F1 over time", {"Live": live("macro_f1"), "Test": test("macro_f1"),
                                      "Critical below": f'{test("macro_f1")} - 0.05'},
               {"Live": BLUE, "Test": GREY, "Critical below": BAD}, "The 7-date score as it was at each moment.",
               extra={"decimals": 3}, overrides=[override("Test", **DASHED), override("Critical below", **DASHED)]), 10, 6),
    ]


def service() -> list[tuple[Panel, int, int]]:
    """Is the API healthy? Traffic, speed, errors, and what it answers."""
    quantile = ('histogram_quantile({q}, sum by (le) (rate('
                'flight_api_request_duration_seconds_bucket{{endpoint="/classify"}}[1h])))')
    total = 'sum(increase(flight_api_predictions_total{mode="live"}[6h]))'
    mix = {CLASS_TEXT[name]: f'sum(increase(flight_api_predictions_total{{mode="live", prediction="{name}"}}[6h])) / {total}'
           for name in CLASS_TEXT}
    return [
        (lines("Throughput, flights per hour",
               {"Model": 'sum(increase(flight_api_flights_total{mode="live", source="model"}[3h])) / 3',
                "Fallback": 'sum(increase(flight_api_flights_total{mode="live", source="fallback"}[3h])) / 3'},
               {"Model": BLUE, "Fallback": ORANGE}, "Average of the last 3 hours. The leaderboard sends 1,000 flights every "
               "30 minutes.", "none",
               {"min": 0, "decimals": 0}), 6, 8),
        (lines("Latency of /classify", {"p50": quantile.format(q=0.5), "p95": quantile.format(q=0.95),
                                        "p99": quantile.format(q=0.99)},
               {"p50": AQUA, "p95": BLUE, "p99": ORANGE}, "Alert when p95 stays above 2.5 s.", "s",
               {"min": 0, "decimals": 1}), 6, 8),
        (lines("Errors per hour", {"4xx": f'sum(increase({REQUESTS}, status=~"4.."}}[1h])) or vector(0)',
                                   "5xx": f'sum(increase({REQUESTS}, status=~"5.."}}[1h])) or vector(0)'},
               {"4xx": BLUE, "5xx": ORANGE}, "4xx: the request was not valid. 5xx: the API failed.", "none",
               {"min": 0, "decimals": 0}), 6, 8),
        (lines("Predicted classes, share over 6 h", mix, {CLASS_TEXT[name]: CLASS_COLOR[name] for name in CLASS_TEXT},
               "A sudden change means different flights or a different model.", "percentunit",
               {"min": 0, "max": 1, "decimals": 1}), 6, 8),
    ]


def infrastructure() -> list[tuple[Panel, int, int]]:
    """Is the machine healthy? CPU, memory and disk of the VM, and what our two containers use."""
    processes = {"API": 'max(process_resident_memory_bytes{job="api"})',
                 "Monitoring job": 'max(process_resident_memory_bytes{job="monitor"})'}
    cpu = {name: f'100 * max(rate(process_cpu_seconds_total{{job="{job}"}}[30m]))'
           for name, job in (("API", "api"), ("Monitoring job", "monitor"))}
    colors = {"API": BLUE, "Monitoring job": AQUA}
    used = steps((INK, None), (WARN, 85), (BAD, 95))
    return [
        (stat("CPU", {"": CPU}, "All cores of the VM, last 5 minutes.", "percent", 0, used), 6, 3),
        (stat("Memory", {"": MEMORY}, "Alert from 90%.", "percent", 0, steps((INK, None), (WARN, 90), (BAD, 95))), 6, 3),
        (stat("Disk", {"": DISK}, "Alert from 85%. When it is full the API loses prediction logs.", "percent", 0, used), 6, 3),
        (stat("Disk free", {"": f"max(node_filesystem_avail_bytes{ROOT_DISK})"}, "", "bytes", 1), 6, 3),
        (lines("VM usage", {"CPU": CPU, "Memory": MEMORY, "Disk": DISK}, {"CPU": BLUE, "Memory": AQUA, "Disk": ORANGE},
               "", "percent", {"min": 0, "max": 100, "decimals": 0}), 8, 8),
        (lines("Memory by process", processes, colors, "", "bytes", {"min": 0, "decimals": 0}), 8, 8),
        (lines("CPU by process", cpu, colors, "Average of the last 30 minutes; 100% is one whole core.", "percent", {"min": 0, "decimals": 0}), 8, 8),
    ]


def drift() -> list[tuple[Panel, int, int]]:
    """Do the flights still look like the training ones? To investigate, not a reason to retrain alone."""
    psi = steps((INK, None), (WARN, 0.1), (BAD, 0.25))
    return [
        (stat("Predicted classes, PSI", {"": "max(flight_monitor_prediction_psi)"},
              "How far the predicted classes are from the test period: 0 is the same, 0.1 a moderate change, 0.25 a large "
              "one. Empty until the model has 7 flight dates.", decimals=3, limits=psi), 6, 4),
        (stat("Largest input PSI", {"": "max(flight_monitor_feature_psi)"}, "The input that moved the most since training.",
              decimals=3, limits=psi), 6, 4),
        (stat("Largest share of unseen values", {"": "max(flight_monitor_unseen_share)"},
              "Airlines, airports or states that were not in the training data.", "percentunit", 2,
              steps((INK, None), (WARN, 0.001), (BAD, 0.01))), 6, 4),
        (stat("Flights compared", {"": 'max(flight_monitor_window_flights{window="drift"})'},
              "The last 7 complete flight dates, whichever model answered them.", "short", 1), 6, 4),
        (bars("Drift by input, PSI", {"PSI": "max by (feature) (flight_monitor_feature_psi)"}, {"PSI": BLUE},
              "Warning from 0.1, critical from 0.25.", key="feature", horizontal=True,
              extra={"decimals": 3}), 12, 10),
        (lines("Drift over time, largest PSI", {"Inputs": "max(flight_monitor_feature_psi)",
                                                "Predicted classes": "max(flight_monitor_prediction_psi)"},
               {"Inputs": BLUE, "Predicted classes": AQUA}, "", extra={"min": 0, "decimals": 3}), 12, 10),
    ]


def subgroups() -> list[tuple[Panel, int, int]]:
    """Is an airline or an airport doing worse than it did on the test?"""
    def ranking(title: str, group: str, name: str) -> Panel:
        """Every subgroup of one column, the largest drop first."""
        label = f'{{group="{group}"}}'
        score, base = (f"max by (value) (flight_monitor_group_{gauge}{label})" for gauge in ("macro_f1", "baseline_macro_f1"))
        return table(title, {"Flights": f"max by (value) (flight_monitor_group_flights{label})", "Macro-F1 live": score,
                             "Macro-F1 test": base, "Live − test": f"{score} - {base}"}, {"value": name},
                     "With at least 200 scored flights. Amber below -0.08, the limit of the alert.", "Live − test", False,
                     [override("Flights", unit="none", decimals=0), override("Macro-F1 live", decimals=3),
                      override("Macro-F1 test", decimals=3),
                      override("Live − test", decimals=3, thresholds=steps((WARN, None), (INK, -0.08)),
                               color={"mode": "thresholds"}, custom__cellOptions={"type": "color-text"})])
    return [(ranking("Airlines, largest drop first", "OP_UNIQUE_CARRIER", "Airline"), 12, 11),
            (ranking("Origin airports, largest drop first", "ORIGIN", "Airport"), 12, 11)]


def pipeline() -> list[tuple[Panel, int, int]]:
    """Can the numbers above be trusted? The monitoring job itself."""
    return [
        (stat("Last round", {"": "time() - max(flight_monitor_last_run_timestamp_seconds)"}, "One every 15 minutes.", "s", 0,
              steps((INK, None), (WARN, 2700))), 4, 4),
        (stat("Round duration", {"": "max(flight_monitor_last_run_duration_seconds)"},
              "A deploy waits about a minute for the first round.", "s", 1, steps((INK, None), (WARN, 45))), 4, 4),
        (stat("Failed rounds, 24 h", {"": "sum(increase(flight_monitor_run_failures_total[24h])) or vector(0)"}, "", "none", 0,
              steps((INK, None), (WARN, 1))), 4, 4),
        (stat("Flights in the logs", {"": "max(flight_monitor_flights_read)"}, "Live flights of the last 14 days.", "short", 1), 4, 4),
        (stat("With their label", {"": "100 * max(flight_monitor_flights_labelled) / max(flight_monitor_flights_read)"},
              "Labels arrive up to 10 hours later, so never quite 100%.", "percent", 1), 4, 4),
        (stat("Answered by the model, last 7 dates", {"": "1 - max(flight_monitor_fallback_share)"}, "The rest came from the fallback rule.",
              "percentunit", 1, steps((BAD, None), (INK, 0.9999))), 4, 4),
    ]


def layout(sections: list[tuple[str, bool, list[tuple[Panel, int, int]]]]) -> list[Panel]:
    """Place the panels left to right, top to bottom, 24 columns wide; a titled section gets a row.

    A collapsed row holds its own panels, as Grafana expects; the next row follows right below it.
    """
    placed: list[Panel] = []
    y = next_id = 0
    for title, collapsed, panels in sections:
        into = placed
        if title:
            next_id += 1
            row: Panel = {"type": "row", "title": title, "id": next_id, "collapsed": collapsed, "panels": [],
                          "gridPos": {"h": 1, "w": 24, "x": 0, "y": y}}
            placed.append(row)
            y += 1
            into = row["panels"] if collapsed else placed
        x, line_y, line_h = 0, y, 0
        for item, width, height in panels:
            if x + width > 24:
                x, line_y, line_h = 0, line_y + line_h, 0
            next_id += 1
            into.append({**item, "id": next_id, "gridPos": {"h": height, "w": width, "x": x, "y": line_y}})
            x, line_h = x + width, max(line_h, height)
        if not collapsed:
            y = line_y + line_h
    return placed


def build() -> dict[str, Any]:
    """The whole dashboard."""
    return {
        "uid": "flight-delay-monitoring", "title": "Flight Delay | Model and Service Monitoring",
        "description": "Built by scripts/build_dashboard.py. The model's scores come from the live flights and the labels "
                       "the leaderboard sends back (src/monitoring/job.py).",
        "tags": ["flight-delay", "monitoring"], "timezone": "utc", "editable": False, "graphTooltip": 1,
        "refresh": "1m", "time": {"from": "now-24h", "to": "now"}, "schemaVersion": 41, "version": 1,
        "templating": {"list": []}, "annotations": {"list": []},
        "panels": layout([
            ("", False, overview()),
            ("Model performance", False, model()),
            ("Service", False, service()),
            ("Infrastructure", False, infrastructure()),
            ("Data drift", True, drift()),
            ("Airlines and airports", True, subgroups()),
            ("Monitoring job", True, pipeline()),
        ]),
    }


def render() -> str:
    """The dashboard as the text of its file."""
    return json.dumps(build(), indent=2, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    OUTPUT.write_text(render(), encoding="utf-8")
    print(f"Wrote {OUTPUT}")

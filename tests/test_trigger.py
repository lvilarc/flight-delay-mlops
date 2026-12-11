"""trigger.py: when the published metrics ask for a retraining."""

import io

import pytest

from src.training import trigger


def metrics(score=0.35, test=0.359, dates=7, mismatch=0):
    """What the monitoring job publishes, in Prometheus' text format."""
    text = f"""# HELP flight_monitor_performance The metric on the performance window
flight_monitor_version_mismatch {float(mismatch)}
flight_monitor_performance{{metric="accuracy"}} 0.1
flight_monitor_baseline{{metric="macro_f1"}} {test}
flight_monitor_window_dates{{window="drift"}} 7.0
flight_monitor_window_dates{{window="performance"}} {float(dates)}
"""
    return text if score is None else text + f'flight_monitor_performance{{metric="macro_f1"}} {score}\n'


@pytest.mark.parametrize("published, retrain, reason", [
    (metrics(score=0.320), True, "performance dropped"),
    (metrics(score=0.335), False, "no degradation"),            # below the test score, within the margin
    (metrics(score=0.320, dates=6), False, "too early"),
    (metrics(score=None), False, "no score"),
    (metrics(score=0.320, mismatch=1), False, "no score"),      # the test score is another model's
    ("", False, "no score"),
])
def test_only_a_confirmed_drop_retrains(published, retrain, reason):
    decision, text = trigger.decide(published, margin=0.03)
    assert decision is retrain
    assert text.startswith(reason)


def test_the_margin_comes_from_the_config_unless_given(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO(metrics(score=0.335)))
    assert trigger.main([]) is False
    monkeypatch.setattr("sys.stdin", io.StringIO(metrics(score=0.335)))
    assert trigger.main(["--margin", "0.01"]) is True
    assert capsys.readouterr().out.splitlines()[-1] == "retrain=true"


def test_the_metric_names_are_the_ones_the_job_publishes():
    """A metric renamed in job.py would leave the trigger silent for ever."""
    prometheus_client = pytest.importorskip("prometheus_client")
    from src.monitoring import job

    registry = prometheus_client.CollectorRegistry()
    job.Metrics(registry).version_mismatch.set(0)
    names = {metric.name for metric in registry.collect()}
    assert {"flight_monitor_version_mismatch", "flight_monitor_performance", "flight_monitor_baseline",
            "flight_monitor_window_dates"} <= names

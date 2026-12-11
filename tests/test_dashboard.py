"""The Grafana dashboard: its JSON is the output of scripts/build_dashboard.py and knows every alert."""

import re
from pathlib import Path

from scripts import build_dashboard

RULES = Path(__file__).parent.parent / "deploy/app/prometheus/alert_rules.yml"


def test_the_committed_json_is_what_the_script_builds():
    """If this fails: uv run python scripts/build_dashboard.py, and commit the JSON."""
    assert build_dashboard.OUTPUT.read_text(encoding="utf-8") == build_dashboard.render()


def test_every_alert_has_its_plain_words():
    """An alert without a text would show its raw name on the dashboard."""
    names = set(re.findall(r"- alert: (\w+)", RULES.read_text(encoding="utf-8")))
    assert names == set(build_dashboard.ALERT_TEXT)

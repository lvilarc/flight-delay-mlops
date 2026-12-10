"""Point-in-time historical aggregate features for offline experiments."""

import numpy as np
import pandas as pd
import pytest

from src.training.history_features import build_features, feature_columns


def test_seven_day_features_use_only_previous_complete_dates():
    frame = pd.DataFrame(
        {
            "FL_DATE": [
                "2022-01-01",
                "2022-01-02",
                "2022-01-07",
                "2022-01-08",
                "2022-01-08",
                "2022-01-09",
            ],
            "ORIGIN": ["JFK", "JFK", "JFK", "JFK", "LAX", "JFK"],
            "ARR_DELAY": [20.0, 40.0, -10.0, 60.0, 30.0, -5.0],
        }
    )

    features = build_features(frame, "origin", "7d", smoothing=0)
    mean, late_rate, severe_rate = feature_columns("origin", "7d")

    assert features.loc[3, mean] == pytest.approx(50 / 3)
    assert features.loc[3, late_rate] == pytest.approx(2 / 3)
    assert features.loc[3, severe_rate] == pytest.approx(0)
    assert features.loc[5, mean] == pytest.approx(30)
    assert features.loc[5, late_rate] == pytest.approx(2 / 3)
    assert features.loc[5, severe_rate] == pytest.approx(1 / 3)
    assert features.loc[4, mean] == pytest.approx(
        50 / 3
    )  # unseen LAX falls back to prior overall history
    assert "ARR_DELAY" not in features


def test_changing_a_days_outcomes_does_not_change_that_days_features():
    frame = pd.DataFrame(
        {
            "FL_DATE": [
                "2022-01-01",
                "2022-01-02",
                "2022-01-08",
                "2022-01-08",
                "2022-01-09",
            ],
            "OP_UNIQUE_CARRIER": ["AA", "AA", "AA", "AA", "AA"],
            "ARR_DELAY": [20.0, 40.0, 60.0, -10.0, 0.0],
        }
    )
    original = build_features(frame, "carrier", "7d", smoothing=0)
    changed = frame.copy()
    changed.loc[changed.FL_DATE == "2022-01-08", "ARR_DELAY"] = 180.0
    recomputed = build_features(changed, "carrier", "7d", smoothing=0)

    assert original.loc[2:3].equals(recomputed.loc[2:3])
    assert not np.isclose(original.loc[4].iloc[0], recomputed.loc[4].iloc[0])


def test_cumulative_features_use_only_prior_days():
    frame = pd.DataFrame(
        {
            "FL_DATE": ["2022-01-01", "2022-01-01", "2022-01-02"],
            "DEST": ["SFO", "SFO", "SFO"],
            "ARR_DELAY": [20.0, 60.0, -10.0],
        }
    )

    features = build_features(frame, "destination", "all", smoothing=0)
    mean, late_rate, severe_rate = feature_columns("destination", "all")

    assert features.loc[0].isna().all()
    assert features.loc[1].isna().all()
    assert features.loc[2, mean] == pytest.approx(40)
    assert features.loc[2, late_rate] == pytest.approx(1)
    assert features.loc[2, severe_rate] == pytest.approx(0.5)


def test_thirty_day_window_includes_exactly_the_previous_thirty_days():
    frame = pd.DataFrame(
        {
            "FL_DATE": [
                "2021-12-31",
                "2022-01-01",
                "2022-01-02",
                "2022-01-30",
                "2022-01-31",
            ],
            "ORIGIN": ["JFK"] * 5,
            "ARR_DELAY": [1000.0, 20.0, 50.0, 40.0, 60.0],
        }
    )

    features = build_features(frame, "origin", "30d", smoothing=0)
    mean, late_rate, severe_rate = feature_columns("origin", "30d")

    assert features.loc[4, mean] == pytest.approx((20 + 50 + 40) / 3)
    assert features.loc[4, late_rate] == pytest.approx(1)
    assert features.loc[4, severe_rate] == pytest.approx(0)


def test_smoothing_shrinks_rare_group_statistics_toward_global_history():
    frame = pd.DataFrame(
        {
            "FL_DATE": ["2022-01-01"] * 20 + ["2022-01-02"],
            "ORIGIN": ["JFK"] + ["LAX"] * 19 + ["JFK"],
            "ARR_DELAY": [100.0] + [0.0] * 19 + [0.0],
        }
    )

    features = build_features(frame, "origin", "all", smoothing=20)
    mean, _, _ = feature_columns("origin", "all")

    assert features.loc[20, mean] == pytest.approx((100 + 20 * 5) / 21)


@pytest.mark.parametrize(
    ("group", "window", "message"),
    [
        ("airport", "7d", "group must be one of"),
        ("origin", "14d", "window must be one of"),
    ],
)
def test_unknown_group_or_window_is_rejected(group, window, message):
    frame = pd.DataFrame(
        {"FL_DATE": ["2022-01-01"], "ARR_DELAY": [10.0], "ORIGIN": ["JFK"]}
    )
    with pytest.raises(ValueError, match=message):
        build_features(frame, group, window)

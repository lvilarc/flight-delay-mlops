"""drift.py: bins, shares and PSI, on small hand-made samples."""

import math

import pandas as pd
import pytest

from src.monitoring import drift


def test_every_drift_feature_has_a_known_binning():
    """The 10 features of D-015: the 12 model features without MONTH and DAY_OF_MONTH."""
    assert len(drift.BINNING) == 10
    assert "MONTH" not in drift.BINNING and "DAY_OF_MONTH" not in drift.BINNING
    assert set(drift.BINNING.values()) == {"value", "hour", "decile"}


def test_decile_edges_put_a_tenth_of_the_reference_in_each_bin():
    reference = pd.Series(range(1, 101))            # 1..100
    edges = drift.decile_edges(reference)
    assert len(edges) == 9
    bins = drift.to_bins(reference, "decile", edges)
    assert set(drift.shares(bins).values()) == {0.1}


def test_repeated_deciles_are_merged():
    """Half the reference is the same value: its deciles collapse into one edge."""
    reference = pd.Series([5.0] * 50 + list(range(6, 56)))
    edges = drift.decile_edges(reference)
    assert len(edges) == len(set(edges)) < 9


def test_values_outside_the_reference_fall_in_the_outer_bins():
    edges = drift.decile_edges(pd.Series(range(1, 101)))
    bins = drift.to_bins(pd.Series([-1000.0, 5000.0]), "decile", edges)
    assert list(bins) == ["0", str(len(edges))]


def test_decile_bins_need_edges():
    with pytest.raises(ValueError, match="edges"):
        drift.to_bins(pd.Series([1.0]), "decile")


def test_hour_bins_turn_2400_into_midnight():
    bins = drift.to_bins(pd.Series([5, 930, 1459, 2359, 2400]), "hour")
    assert list(bins) == ["0", "9", "14", "23", "0"]


def test_nulls_are_left_out_of_the_bins():
    bins = drift.to_bins(pd.Series(["AA", None, "DL"]), "value")
    assert list(bins) == ["AA", "DL"]


def test_value_bins_are_strings_so_they_match_after_json():
    """A weekday read from JSON is "3", not 3: both sides must use the same label."""
    assert drift.shares(drift.to_bins(pd.Series([3, 3, 5, 5]), "value")) == {"3": 0.5, "5": 0.5}


def test_unknown_binning_is_rejected():
    with pytest.raises(ValueError, match="Unknown binning"):
        drift.to_bins(pd.Series([1]), "month")


def test_psi_is_zero_for_the_same_distribution():
    dist = {"AA": 0.5, "DL": 0.3, "UA": 0.2}
    assert drift.psi(dist, dist) == 0.0


def test_psi_matches_the_formula():
    ref, cur = {"a": 0.5, "b": 0.5}, {"a": 0.7, "b": 0.3}
    expected = (0.7 - 0.5) * math.log(0.7 / 0.5) + (0.3 - 0.5) * math.log(0.3 / 0.5)
    assert drift.psi(ref, cur) == pytest.approx(expected)


def test_psi_counts_a_value_missing_on_one_side():
    """A new value raises the PSI instead of being ignored (its reference share becomes eps)."""
    ref = {"a": 1.0}
    cur = {"a": 0.9, "new": 0.1}
    assert drift.psi(ref, cur) > 0.25

"""Which days each part of a training run covers: the train/validation folds, the period the
registered model is trained on, and the test period (D-008, D-009).

Only dates, no data, so the boundaries can be checked without the CSVs. The strategies:

- calendar: one fold, train = 2022, validation = 2023 Jan-Jun, test = 2023 Jul-Dec. The first
  fixed holdout; the model trained on the fold is the one registered.
- expanding (main): the last test_ratio of the days is the test, the rest is the development
  period. It is cut into n_folds + 1 blocks; fold i trains on every block before block i + 1
  and validates on block i + 1, so the training window grows with each fold.
- blocked (comparison only): the development period is cut into 2 * n_folds blocks; fold i
  trains on block 2i and validates on block 2i + 1. Each fold trains on a few months only, so
  its validation months are never in its training data.

With expanding and blocked the folds only measure the config: the registered model is trained
again on the whole development period. Splits are on whole days, so a day's flights are never
in two parts, and nothing is shuffled.
"""

from dataclasses import dataclass
from datetime import date, timedelta

Period = tuple[date, date]          # first and last day, both included

STRATEGIES = ("calendar", "expanding", "blocked")
CALENDAR_TRAIN = (date(2022, 1, 1), date(2022, 12, 31))
CALENDAR_VALIDATION = (date(2023, 1, 1), date(2023, 6, 30))
CALENDAR_TEST = (date(2023, 7, 1), date(2023, 12, 31))


@dataclass(frozen=True)
class Fold:
    """One train/validation pair. Validation always comes after train."""

    train: Period
    validation: Period


@dataclass(frozen=True)
class SplitPlan:
    """The folds to measure the config on, the period the registered model trains on, and the test."""

    strategy: str
    folds: tuple[Fold, ...]
    final_train: Period
    test: Period

    @property
    def development(self) -> Period:
        """Every day the folds and the final model use: what train.py loads. The test is never in it."""
        return self.folds[0].train[0], max(self.final_train[1], self.folds[-1].validation[1])

    @property
    def validation_span(self) -> Period:
        """From the first fold's validation start to the last fold's validation end."""
        return self.folds[0].validation[0], self.folds[-1].validation[1]


def validate_data_cutoff(days: Period, data_end: date) -> Period:
    """Reject raw data newer than the explicitly approved training cutoff."""
    if days[1] > data_end:
        raise ValueError(
            f"Raw data ends at {days[1]}, after configured split.data_end {data_end}; "
            "refusing to train on data beyond the approved cutoff"
        )
    return days


def make_plan(strategy: str, days: Period, n_folds: int, test_ratio: float) -> SplitPlan:
    """The plan for one strategy over the days the raw data covers.

    `days` and the two numbers are only used by expanding and blocked; calendar has fixed dates.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown split strategy {strategy!r}, expected one of {list(STRATEGIES)}")
    if strategy == "calendar":
        fold = Fold(CALENDAR_TRAIN, CALENDAR_VALIDATION)
        return SplitPlan(strategy, (fold,), final_train=CALENDAR_TRAIN, test=CALENDAR_TEST)

    if n_folds < 2:
        raise ValueError("n_folds must be at least 2 (calendar is the single holdout)")
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1")

    first, last = days
    n_days = (last - first).days + 1
    n_dev = int(n_days * (1 - test_ratio))          # days before the test
    n_blocks = n_folds + 1 if strategy == "expanding" else 2 * n_folds
    if n_dev < n_blocks:
        raise ValueError(f"{n_dev} development days are not enough for {n_folds} {strategy} folds")

    # Block edges as day positions, e.g. 620 days in 4 blocks: [0, 155, 310, 465, 620]
    edges = [n_dev * i // n_blocks for i in range(n_blocks + 1)]

    def span(start: int, stop: int) -> Period:
        """Day positions [start, stop) as their first and last day."""
        return first + timedelta(days=start), first + timedelta(days=stop - 1)

    if strategy == "expanding":
        folds = [Fold(span(0, edges[i + 1]), span(edges[i + 1], edges[i + 2])) for i in range(n_folds)]
    else:
        folds = [Fold(span(edges[2 * i], edges[2 * i + 1]), span(edges[2 * i + 1], edges[2 * i + 2]))
                 for i in range(n_folds)]
    return SplitPlan(strategy, tuple(folds), final_train=span(0, n_dev), test=span(n_dev, n_days))

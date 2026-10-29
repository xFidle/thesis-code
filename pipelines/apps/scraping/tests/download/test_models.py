from __future__ import annotations

import logging
from collections import Counter

import pytest

from scraping.download.models import DownloadMetadata, ProgressTracker

_LOGGER = logging.LoggerAdapter(logging.getLogger(__name__))


# ===========================
# `DownloadMetadata.failures`
# ===========================
@pytest.mark.parametrize(
    ("failure_kinds", "expected"),
    [
        (Counter[str](), 0),
        (Counter({"HTTPError": 4}), 4),
        (Counter({"HTTPError": 4, "TimeoutError": 2, "OSError": 1}), 7),
    ],
    ids=["nothing_failed", "one_kind", "several_kinds"],
)
def test_failures_sum_every_kind_of_failure(failure_kinds: Counter[str], expected: int) -> None:
    metadata = DownloadMetadata(total=10, successes=3, failure_kinds=failure_kinds)
    assert metadata.failures == expected


# ==================================
# `DownloadMetadata.success_percent`
# ==================================
@pytest.mark.parametrize(
    ("successes", "failure_kinds", "not_attempted", "expected"),
    [
        (6, Counter({"HTTPError": 2}), 2, 75.0),
        (4, Counter[str](), 0, 100.0),
        (0, Counter({"HTTPError": 3}), 0, 0.0),
        (0, Counter[str](), 10, 0.0),
    ],
    ids=["some_failed", "all_succeeded", "all_failed", "nothing_attempted"],
)
def test_success_percent_is_the_success_share_of_attempted(
    successes: int, failure_kinds: Counter[str], not_attempted: int, expected: float
) -> None:
    metadata = DownloadMetadata(total=10, successes=successes, failure_kinds=failure_kinds, not_attempted=not_attempted)
    assert metadata.success_percent == pytest.approx(expected)


# ==========================
# `DownloadMetadata.summary`
# ==========================
@pytest.mark.parametrize(
    ("successes", "failure_kinds", "not_attempted", "expected"),
    [
        (
            6,
            Counter({"HTTPError": 2}),
            2,
            "total=10 successes=6 failures=2 not_attempted=2 success_rate=75.00% failure_kinds=HTTPError:2",
        ),
        (
            8,
            Counter[str](),
            2,
            "total=10 successes=8 failures=0 not_attempted=2 success_rate=100.00%",
        ),
        (
            3,
            Counter({"TimeoutError": 1, "HTTPError": 4, "OSError": 2}),
            0,
            (
                "total=10 successes=3 failures=7 not_attempted=0 success_rate=30.00% "
                "failure_kinds=HTTPError:4 OSError:2 TimeoutError:1"
            ),
        ),
    ],
    ids=["with_failures", "nothing_failed", "several_kinds_worst_first"],
)
def test_summary_reports_every_counter_and_orders_failure_kinds_by_how_often_they_happened(
    successes: int, failure_kinds: Counter[str], not_attempted: int, expected: str
) -> None:
    metadata = DownloadMetadata(total=10, successes=successes, failure_kinds=failure_kinds, not_attempted=not_attempted)
    assert metadata.summary == expected


# =============================
# `ProgressTracker.to_metadata`
# =============================
def test_to_metadata_carries_every_counter_across() -> None:
    tracker = ProgressTracker(total=10, logger=_LOGGER)
    for set_id in ("1", "2", "3", "4"):
        tracker.succeeded(set_id)
    tracker.failed("5", "HTTPError", "404")
    tracker.failed("6", "HTTPError", "500")
    tracker.failed("7", "OSError", "disk full")
    for set_id in ("8", "9", "10"):
        tracker.skipped(set_id, "not found")
    assert tracker.to_metadata() == DownloadMetadata(
        total=10, successes=4, failure_kinds=Counter({"HTTPError": 2, "OSError": 1}), not_attempted=3
    )


# ==================
# `ProgressTracker`
# ==================
def test_each_tracker_gets_its_own_failure_kinds() -> None:
    first = ProgressTracker(total=10, logger=_LOGGER)
    second = ProgressTracker(total=10, logger=_LOGGER)
    first.failed("1", "HTTPError", "404")
    assert second.failure_kinds == Counter[str]()

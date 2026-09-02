from __future__ import annotations

from collections import Counter

import pytest

from scraper.download.models import DownloadMetadata, ProgressInfo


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
    ids=["nothing-failed", "one-kind", "several-kinds"],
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
    ids=["some-failed", "all-succeeded", "all-failed", "nothing-attempted"],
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
    ids=["with-failures", "nothing-failed", "several-kinds-worst-first"],
)
def test_summary_reports_every_counter_and_orders_failure_kinds_by_how_often_they_happened(
    successes: int, failure_kinds: Counter[str], not_attempted: int, expected: str
) -> None:
    metadata = DownloadMetadata(total=10, successes=successes, failure_kinds=failure_kinds, not_attempted=not_attempted)
    assert metadata.summary == expected


# ==========================
# `ProgressInfo.to_metadata`
# ==========================
def test_to_metadata_carries_every_counter_across() -> None:
    info = ProgressInfo(total=10, successes=4, not_attempted=3, failure_kinds=Counter({"HTTPError": 2, "OSError": 1}))
    assert info.to_metadata() == DownloadMetadata(
        total=10, successes=4, failure_kinds=Counter({"HTTPError": 2, "OSError": 1}), not_attempted=3
    )


# ===============
# `ProgressInfo`
# ===============
def test_each_progress_info_gets_its_own_failure_kinds() -> None:
    first = ProgressInfo(total=10)
    second = ProgressInfo(total=10)
    first.failure_kinds["HTTPError"] += 1
    assert second.failure_kinds == Counter[str]()

from __future__ import annotations

import pytest

from scraping.lists.models import ScrapeMetadata, ScrapeResult
from tests.scraping.conftest import CatalogFactory, OverviewFactory


# ===========================
# `ScrapeMetadata.skip_rate`
# ===========================
@pytest.mark.parametrize(
    ("seen", "skipped", "expected"),
    [
        (10, 3, 0.3),
        (0, 0, 0.0),
    ],
    ids=["some-skipped", "nothing-seen"],
)
def test_skip_rate_is_the_skipped_share_of_seen(seen: int, skipped: int, expected: float) -> None:
    metadata = ScrapeMetadata(seen=seen, kept=seen - skipped, skipped=skipped)
    assert metadata.skip_rate == pytest.approx(expected)


# =========================
#  `ScrapeMetadata.__add__`
# =========================
def test_adding_metadata_sums_the_counters() -> None:
    left = ScrapeMetadata(seen=5, kept=2, skipped=3)
    right = ScrapeMetadata(seen=4, kept=1, skipped=3)
    assert left + right == ScrapeMetadata(seen=9, kept=3, skipped=6)


@pytest.mark.parametrize(
    ("metadata"),
    [
        (ScrapeMetadata.default()),
        (ScrapeMetadata(seen=5, kept=2, skipped=3)),
    ],
    ids=["default", "populated"],
)
def test_adding_default_results_does_nothing(metadata: ScrapeMetadata) -> None:
    assert metadata + ScrapeMetadata.default() == metadata


# =======================
# `ScrapeResult.summary`
# =======================
def test_summary_reports_duplicates_and_a_percentage_skip_rate(
    overview: OverviewFactory, catalog: CatalogFactory
) -> None:
    c = catalog(overview("75192"), overview("75192"), overview("10179"))
    result = ScrapeResult(c, ScrapeMetadata(seen=10, kept=7, skipped=3))
    assert result.summary == "seen=10 kept=7 skipped=3 duplicates=1 unique=2 skip_rate=30.0%"

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol, Self

import pytest

from scraper.models import (
    ScrapeMetadata,
    ScrapeResult,
    SetOverview,
    SetsCatalog,
    SourceName,
    catalog_filename,
    combine_source_names,
    convert_results_to_catalog,
)
from tests.scraper.helpers import scrape_result, set_overview, sets_catalog


# Shared merging logigc
class Mergeable(Protocol):
    def __add__(self, other: Self, /) -> Self: ...


_MERGEABLES = [
    pytest.param(
        ScrapeMetadata(seen=10, kept=6, skipped=4),
        ScrapeMetadata(seen=3, kept=1, skipped=2),
        ScrapeMetadata(seen=1, kept=1, skipped=0),
        ScrapeMetadata.default(),
    ),
    pytest.param(
        sets_catalog(["75192"]),
        sets_catalog(["10179"]),
        sets_catalog(["7965"]),
        SetsCatalog.default(),
    ),
    pytest.param(
        scrape_result(["75192"], seen=2, kept=1, skipped=1),
        scrape_result(["10179"], seen=3, kept=1, skipped=2),
        scrape_result(["7965"], seen=1, kept=1, skipped=0),
        ScrapeResult.default(),
    ),
]


@pytest.mark.parametrize(("first", "second", "third", "default"), _MERGEABLES)
def test_merge_is_associative(first: Mergeable, second: Mergeable, third: Mergeable, default: Mergeable) -> None:
    assert (first + second) + third == first + (second + third)


@pytest.mark.parametrize(("first", "second", "third", "default"), _MERGEABLES)
def test_default_is_a_merge_identity(first: Mergeable, second: Mergeable, third: Mergeable, default: Mergeable) -> None:
    assert first + default == first
    assert default + first == first


@pytest.mark.parametrize(("first", "second", "third", "default"), _MERGEABLES)
def test_folding_matches_pairwise_merges(
    first: Mergeable, second: Mergeable, third: Mergeable, default: Mergeable
) -> None:
    assert sum([first, second, third], default) == first + second + third


@pytest.mark.parametrize(("first", "second", "third", "default"), _MERGEABLES)
def test_folding_nothing_yields_the_default(
    first: Mergeable, second: Mergeable, third: Mergeable, default: Mergeable
) -> None:
    assert sum([], default) == default


# SetOverview specific tests


@pytest.mark.parametrize(
    ("results", "expected_total", "expected_unique"),
    [
        pytest.param([], 0, 0),
        pytest.param([set_overview("75192")], 1, 1),
        pytest.param([set_overview("75192"), set_overview("10179")], 2, 2),
        pytest.param(
            [set_overview("75192", SourceName.SEYMOURIA_LDR), set_overview("75192", SourceName.EUROBRICKS_LDR)], 2, 1
        ),
    ],
)
def test_convert_results_to_catalog_counts(
    results: list[SetOverview], expected_total: int, expected_unique: int
) -> None:
    catalog = convert_results_to_catalog(results)
    assert (catalog.total_count, catalog.unique_count) == (expected_total, expected_unique)


def test_convert_results_to_catalog_keeps_every_row() -> None:
    results = [set_overview("75192", SourceName.SEYMOURIA_LDR), set_overview("75192", SourceName.EUROBRICKS_LDR)]
    assert convert_results_to_catalog(results).sets == results


@pytest.mark.parametrize(
    ("left", "right", "expected_total", "expected_unique"),
    [
        pytest.param([], [], 0, 0),
        pytest.param([set_overview("75192")], [], 1, 1),
        pytest.param([], [set_overview("75192")], 1, 1),
        pytest.param([set_overview("75192")], [set_overview("10179")], 2, 2),
        pytest.param([set_overview("75192")], [set_overview("75192")], 2, 1),
    ],
)
def test_merge_recomputes_counts(
    left: list[SetOverview], right: list[SetOverview], expected_total: int, expected_unique: int
) -> None:
    merged = convert_results_to_catalog(left) + convert_results_to_catalog(right)
    assert (merged.total_count, merged.unique_count) == (expected_total, expected_unique)


def test_merge_preserves_left_then_right_order() -> None:
    left = [set_overview("75192"), set_overview("10179")]
    right = [set_overview("7965")]
    merged = convert_results_to_catalog(left) + convert_results_to_catalog(right)
    assert merged.sets == left + right


# ScrapeMetadata specific tests


@pytest.mark.parametrize(
    ("seen", "skipped", "expected"),
    [
        pytest.param(0, 0, 0.0),
        pytest.param(10, 0, 0.0),
        pytest.param(10, 4, 0.4),
        pytest.param(4, 4, 1.0),
    ],
)
def test_skip_rate(seen: int, skipped: int, expected: float) -> None:
    metadata = ScrapeMetadata(seen=seen, kept=seen - skipped, skipped=skipped)
    assert metadata.skip_rate == pytest.approx(expected)


def test_merge_metadata_sums_every_field() -> None:
    left = ScrapeMetadata(seen=10, kept=6, skipped=4)
    right = ScrapeMetadata(seen=3, kept=1, skipped=2)
    assert left + right == ScrapeMetadata(seen=13, kept=7, skipped=6)


def test_merge_scrape_result_merges_both_halves() -> None:
    left = scrape_result(["75192"], seen=2, kept=1, skipped=1)
    right = scrape_result(["10179"], seen=3, kept=1, skipped=2)
    merged = left + right
    assert merged.catalog == left.catalog + right.catalog
    assert merged.metadata == left.metadata + right.metadata


# Filenames contract tests


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        pytest.param((), ""),
        pytest.param((SourceName.STONE_WARS,), "stone_wars"),
        pytest.param((SourceName.SEYMOURIA_LDR, SourceName.EUROBRICKS_LDD), "eurobricks_ldd_seymouria_ldr"),
        pytest.param((SourceName.STONE_WARS, SourceName.STONE_WARS), "stone_wars_stone_wars"),
    ],
)
def test_combine_source_names(names: tuple[SourceName, ...], expected: str) -> None:
    assert combine_source_names(*names) == expected


def test_combine_source_names_is_order_independent() -> None:
    left, right = SourceName.SEYMOURIA_LDR, SourceName.EUROBRICKS_LDD
    assert combine_source_names(left, right) == combine_source_names(right, left)


def test_catalog_filename_is_order_independent() -> None:
    left, right = SourceName.SEYMOURIA_LDR, SourceName.EUROBRICKS_LDD
    assert catalog_filename(left, right) == catalog_filename(right, left)

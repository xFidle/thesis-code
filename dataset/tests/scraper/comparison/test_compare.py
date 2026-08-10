from __future__ import annotations

import pytest

from scraper.comparison.compare import compare_against
from scraper.models import SetOverview, SetsCatalog, SourceName, convert_results_to_catalog

_ANY_SOURCE = next(iter(SourceName))


def _catalog(ids: list[str]) -> SetsCatalog:
    return convert_results_to_catalog(
        [SetOverview(id=id, name=f"Set {id}", source=_ANY_SOURCE) for id in ids]
    )


@pytest.mark.parametrize(
    ("reference_ids", "candidate_ids", "expected_common", "expected_missing"),
    [
        pytest.param(["75192", "10179"], ["75192", "10179"], {"75192", "10179"}, set()),
        pytest.param(["75192", "10179"], ["75192"], {"75192"}, {"10179"}),
        pytest.param(["75192", "10179"], ["7965"], set(), {"75192", "10179"}),
        pytest.param([], ["75192"], set(), set()),
        pytest.param(["75192"], ["75192", "7965"], {"75192"}, set()),
    ],
)
def test_compare_against_data(
    reference_ids: list[str],
    candidate_ids: list[str],
    expected_common: set[str],
    expected_missing: set[str],
) -> None:
    result = compare_against(_catalog(reference_ids), _catalog(candidate_ids))
    assert (result.common.data, result.missing.data) == (expected_common, expected_missing)


@pytest.mark.parametrize(
    ("reference_ids", "candidate_ids", "expected_common", "expected_missing"),
    [
        pytest.param(["75192", "10179"], ["75192", "10179"], 100.0, 0.0),
        pytest.param(["75192", "10179"], ["75192"], 50.0, 50.0),
        pytest.param(["75192", "10179"], ["7965"], 0.0, 100.0),
        pytest.param([], ["75192"], 0.0, 0.0),
        pytest.param(["75192"], ["75192", "7965"], 100.0, 0.0),
    ],
)
def test_compare_against_percent(
    reference_ids: list[str],
    candidate_ids: list[str],
    expected_common: float,
    expected_missing: float,
) -> None:
    result = compare_against(_catalog(reference_ids), _catalog(candidate_ids))
    assert (result.common.percent, result.missing.percent) == (expected_common, expected_missing)


@pytest.mark.parametrize(
    ("reference_ids", "candidate_ids"),
    [
        pytest.param(["75192", "10179"], ["75192"]),
        pytest.param(["75192", "10179", "7965"], ["7965"]),
        pytest.param(["75192", "75192"], ["10179"]),
    ],
)
def test_compare_against_counts_partition_reference(reference_ids: list[str], candidate_ids: list[str]) -> None:
    result = compare_against(_catalog(reference_ids), _catalog(candidate_ids))
    assert result.common.count + result.missing.count == len(set(reference_ids))

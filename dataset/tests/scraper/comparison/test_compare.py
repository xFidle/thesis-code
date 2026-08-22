from __future__ import annotations

import json
from pathlib import Path

import pytest

from scraper.comparison.compare import compare_against
from scraper.models import SetOverview, SourceName, convert_results_to_catalog
from tests.scraper.helpers import set_overview, sets_catalog


@pytest.mark.parametrize(
    ("reference_ids", "candidate_ids", "expected_common", "expected_missing"),
    [
        pytest.param(["75192", "10179"], ["75192", "10179"], {"75192", "10179"}, set[str]()),
        pytest.param(["75192", "10179"], ["75192"], {"75192"}, {"10179"}),
        pytest.param(["75192", "10179"], ["7965"], set[str](), {"75192", "10179"}),
        pytest.param([], ["75192"], set[str](), set[str]()),
        pytest.param(["75192"], ["75192", "7965"], {"75192"}, set[str]()),
    ],
)
def test_compare_against_data(
    reference_ids: list[str],
    candidate_ids: list[str],
    expected_common: set[str],
    expected_missing: set[str],
) -> None:
    result = compare_against(sets_catalog(reference_ids), sets_catalog(candidate_ids))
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
    result = compare_against(sets_catalog(reference_ids), sets_catalog(candidate_ids))
    assert (result.common.percent, result.missing.percent) == (expected_common, expected_missing)


@pytest.mark.parametrize(
    ("reference_ids", "candidate_ids"),
    [
        pytest.param(["75192", "10179"], ["75192"]),
        pytest.param([], ["75192"]),
        pytest.param(["75192", "75192"], []),
    ],
)
def test_reference_count_is_the_unique_reference_size(reference_ids: list[str], candidate_ids: list[str]) -> None:
    result = compare_against(sets_catalog(reference_ids), sets_catalog(candidate_ids))
    assert result.reference_count == len(set(reference_ids))


@pytest.mark.parametrize(
    ("reference_ids", "candidate_ids"),
    [
        pytest.param(["75192", "10179"], ["75192"]),
        pytest.param(["75192", "10179", "7965"], []),
        pytest.param(["75192"], ["75192"]),
    ],
)
def test_percents_of_a_non_empty_reference_sum_to_one_hundred(
    reference_ids: list[str], candidate_ids: list[str]
) -> None:
    result = compare_against(sets_catalog(reference_ids), sets_catalog(candidate_ids))
    assert result.common.percent + result.missing.percent == pytest.approx(100.0)


def test_an_empty_reference_yields_zero_percents() -> None:
    result = compare_against(sets_catalog([]), sets_catalog(["75192"]))
    assert (result.common.percent, result.missing.percent) == (0.0, 0.0)


def test_duplicate_ids_do_not_change_the_result() -> None:
    once = compare_against(sets_catalog(["75192", "10179"]), sets_catalog(["75192"]))
    twice = compare_against(sets_catalog(["75192", "75192", "10179"]), sets_catalog(["75192", "75192"]))
    assert once == twice


def test_matching_ignores_name_source() -> None:
    reference = convert_results_to_catalog([set_overview("75192", "Falcon", SourceName.EUROBRICKS_LDR)])
    candidate = convert_results_to_catalog([set_overview("75192", "Milenium Falcon", SourceName.SEYMOURIA_LDR)])
    result = compare_against(reference, candidate)
    assert (result.common.data, result.missing.data) == ({"75192"}, set())


def test_summary_format() -> None:
    result = compare_against(sets_catalog(["75192", "10179", "7965"]), sets_catalog(["75192"]))
    assert result.summary == "reference=3 common=1 missing=2 shared=33.33% only_reference=66.67% only_candidate=0.00%"

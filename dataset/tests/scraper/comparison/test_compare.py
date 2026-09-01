from __future__ import annotations

import json
from collections.abc import Callable

import pytest

from scraper.comparison.compare import (
    ComparisionResult,
    ComparisonRecord,
    _calc_common,
    _calc_extra,
    _calc_missing,
    compare_against,
)
from tests.scraper.conftest import CatalogFactory, OverviewFactory

CalcFn = Callable[[set[str], set[str]], ComparisonRecord]


# ============================================
# `_calc_common` / `_calc_missing` / `_calc_extra`
# ============================================
@pytest.mark.parametrize(
    ("calc", "expected_data", "expected_percent"),
    [
        (_calc_common, {"10179", "10182"}, 50.0),
        (_calc_missing, {"75192", "21309"}, 50.0),
        (_calc_extra, {"31120"}, 100 / 3),
    ],
    ids=["common", "missing", "extra"],
)
def test_calc_splits_ids_into_buckets_against_their_own_denominator(
    calc: CalcFn, expected_data: set[str], expected_percent: float
) -> None:
    reference = {"10179", "10182", "75192", "21309"}
    candidate = {"10179", "10182", "31120"}

    record = calc(reference, candidate)

    assert (record.count, record.data) == (len(expected_data), expected_data)
    assert record.percent == pytest.approx(expected_percent)


@pytest.mark.parametrize(
    ("calc", "reference", "candidate"),
    [
        (_calc_common, set[str](), {"10179"}),
        (_calc_missing, set[str](), {"10179"}),
        (_calc_extra, {"10179"}, set[str]()),
    ],
    ids=["common", "missing", "extra"],
)
def test_calc_percent_is_zero_when_its_denominator_is_empty(
    calc: CalcFn, reference: set[str], candidate: set[str]
) -> None:
    record = calc(reference, candidate)

    assert (record.count, record.percent) == (0, 0.0)


# ==================
# `compare_against`
# ==================
def test_compare_against_matches_on_id_alone(overview: OverviewFactory, catalog: CatalogFactory) -> None:
    reference = catalog(overview("75192"), overview("10182"))
    candidate = catalog(overview("75192"), overview("10179"))

    result = compare_against(reference, candidate)

    assert result.common.data == {"75192"}
    assert result.missing.data == {"10182"}
    assert result.extra.data == {"10179"}


def test_counts_recombine_the_buckets(overview: OverviewFactory, catalog: CatalogFactory) -> None:
    reference = catalog(overview("75192"), overview("10182"))
    candidate = catalog(overview("75192"), overview("10179"))

    result = compare_against(reference, candidate)

    assert (result.reference_count, result.candidate_count) == (2, 2)


# ===============================
# `ComparisionResult._to_dict`
# ===============================
def test_to_dict_sorts_sets_into_json_ready_lists() -> None:
    result = ComparisionResult(
        common=ComparisonRecord(count=3, percent=75.0, data={"75192", "10179", "10182"}),
        missing=ComparisonRecord(count=1, percent=25.0, data={"21309"}),
        extra=ComparisonRecord(count=0, percent=0.0, data=set()),
    )

    payload = result._to_dict()

    common = payload.get("common")
    missing = payload.get("missing")
    extra = payload.get("extra")

    assert common is not None
    assert missing is not None
    assert extra is not None

    assert common == {"count": 3, "percent": 75.0, "data": ["10179", "10182", "75192"]}
    assert missing == {"count": 1, "percent": 25.0, "data": ["21309"]}
    assert extra == {"count": 0, "percent": 0.0, "data": []}

    assert json.loads(json.dumps(payload)) == payload

from __future__ import annotations

from pathlib import Path

import pytest

from scraper.models import SetOverview, SetsCatalog, SourceName, convert_results_to_catalog, merge_catalogs

_ANY_SOURCE = next(iter(SourceName))


def _set(id: str, source: SourceName = _ANY_SOURCE, url: str | None = None) -> SetOverview:
    return SetOverview(id=id, name=f"Set {id}", source=source, url=url)


@pytest.mark.parametrize(
    ("results", "expected_total", "expected_unique"),
    [
        pytest.param([], 0, 0),
        pytest.param([_set("75192")], 1, 1),
        pytest.param([_set("75192"), _set("10179")], 2, 2),
        pytest.param([_set("75192", SourceName.SEYMOURIA_LDR), _set("75192", SourceName.EUROBRICKS_LDR)], 2, 1),
    ],
)
def test_convert_results_to_catalog_counts(
    results: list[SetOverview], expected_total: int, expected_unique: int
) -> None:
    catalog = convert_results_to_catalog(results)
    assert (catalog.total_count, catalog.unique_count) == (expected_total, expected_unique)


def test_convert_results_to_catalog_keeps_every_row() -> None:
    results = [_set("75192", SourceName.SEYMOURIA_LDR), _set("75192", SourceName.EUROBRICKS_LDR)]
    assert convert_results_to_catalog(results).sets == results


@pytest.mark.parametrize(
    ("left", "right", "expected_total", "expected_unique"),
    [
        pytest.param([], [], 0, 0),
        pytest.param([_set("75192")], [], 1, 1),
        pytest.param([], [_set("75192")], 1, 1),
        pytest.param([_set("75192")], [_set("10179")], 2, 2),
        pytest.param([_set("75192")], [_set("75192")], 2, 1),
    ],
)
def test_merge_recomputes_counts(
    left: list[SetOverview], right: list[SetOverview], expected_total: int, expected_unique: int
) -> None:
    merged = merge_catalogs(convert_results_to_catalog(left), convert_results_to_catalog(right))
    assert (merged.total_count, merged.unique_count) == (expected_total, expected_unique)


def test_merge_preserves_left_then_right_order() -> None:
    left = [_set("75192"), _set("10179")]
    right = [_set("7965")]
    merged = merge_catalogs(convert_results_to_catalog(left), convert_results_to_catalog(right))
    assert merged.sets == left + right


@pytest.mark.parametrize(
    "results",
    [
        pytest.param([]),
        pytest.param([_set("75192")]),
        pytest.param([_set("75192", url="https://example.com/75192.ldr")]),
        pytest.param([SetOverview(id="75192", name="millenium_falcon", source=SourceName.SEYMOURIA_LDR)]),
    ],
)
def test_save_load_roundtrip(tmp_path: Path, results: list[SetOverview]) -> None:
    catalog = convert_results_to_catalog(results)
    filepath = tmp_path / "catalog.json"
    catalog.save(filepath)
    assert SetsCatalog.load(filepath) == catalog


def test_save_omits_none_url(tmp_path: Path) -> None:
    filepath = tmp_path / "catalog.json"
    overviews = [_set("75192")]
    convert_results_to_catalog(overviews).save(filepath)
    assert "url" not in filepath.read_text()

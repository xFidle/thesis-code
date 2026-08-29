from __future__ import annotations

import json
from pathlib import Path

import pytest

from scraper.models import (
    SetsCatalog,
    SourceName,
    convert_results_to_catalog,
)

from .conftest import OverviewFactory


# ============================
# `convert_results_to_catalog`
# ============================
def test_convert_results_counts_rows_and_distinct_ids(make_overview: OverviewFactory) -> None:
    results = [
        make_overview(id="75192", source=SourceName.SEYMOURIA_LDR),
        make_overview(id="75192", source=SourceName.EUROBRICKS_LDR),
        make_overview(id="10179", source=SourceName.MECABRICKS),
    ]
    catalog = convert_results_to_catalog(results)
    assert (catalog.total_count, catalog.unique_count) == (3, 2)
    assert catalog.sets == results


def test_convert_results_of_nothing_is_the_default() -> None:
    assert convert_results_to_catalog([]) == SetsCatalog.default()


# =====================
# `SetsCatalog.to_dict`
# =====================
def test_to_dict_omits_missing_urls_but_keeps_zero_counts(make_overview: OverviewFactory) -> None:
    sets = [
        make_overview("75192"),
        make_overview("10179", url="http://x/10179"),
    ]
    catalog = convert_results_to_catalog(sets)
    payload = catalog._to_dict()

    assert payload["total_count"] == 2
    s1, s2 = payload["sets"]

    assert "url" not in s1
    assert "url" in s2
    assert s2["url"] == "http://x/10179"


# ========================
# `SetsCatalog._from_dict`
# ========================
def test_from_dict_coerces_source_and_defaults_missing_url() -> None:
    payload = {
        "total_count": 2,
        "unique_count": 2,
        "sets": [
            {"id": "75192", "name": "Millennium Falcon", "source": "MECABRICKS"},
            {"id": "10179", "name": "UCS Millennium Falcon", "source": "EUROBRICKS_LDR", "url": "http://x/10179"},
        ],
    }
    catalog = SetsCatalog._from_dict(payload)
    s1, s2 = catalog.sets

    assert s1.source is SourceName.MECABRICKS
    assert s1.url is None

    assert s2.source is SourceName.EUROBRICKS_LDR
    assert s2.url == "http://x/10179"


def test_from_dict_rejects_an_unknown_source() -> None:
    payload = {
        "total_count": 1,
        "unique_count": 1,
        "sets": [{"id": "75192", "name": "Millennium Falcon", "source": "BRICKLINK"}],
    }
    with pytest.raises(ValueError):
        SetsCatalog._from_dict(payload)


# =======================
# `save / load` roundtrip
# =======================
def test_save_then_load_round_trips_through_ascii_json(tmp_path: Path, make_overview: OverviewFactory) -> None:
    sets = [
        make_overview("10182", name="Café Corner", source=SourceName.MECABRICKS),
        make_overview("75192", url="http://x/75192", source=SourceName.MECABRICKS),
    ]
    catalog = convert_results_to_catalog(sets)
    filepath = tmp_path / SourceName.MECABRICKS.catalog_filename
    catalog.save(filepath)

    assert "\\u00e9" in filepath.read_text()
    assert json.loads(filepath.read_text())["total_count"] == 2
    assert SetsCatalog.load(filepath) == catalog


# =====================
# `SetsCatalog.__add__`
# =====================
def test_merge_concatenates_rows_and_recomputes_counts(make_overview: OverviewFactory) -> None:
    left = convert_results_to_catalog([make_overview("75192", source=SourceName.EUROBRICKS_LDR)])
    right = convert_results_to_catalog([make_overview("75192", source=SourceName.EUROBRICKS_LDD)])
    merged = left + right

    assert merged.sets == left.sets + right.sets
    assert (merged.total_count, merged.unique_count) == (2, 1)
    assert left + SetsCatalog.default() == left

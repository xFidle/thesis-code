from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Protocol

import pytest

from scraper.exceptions import HTMLNodeNotFound, HTMLTextFormatError
from scraper.lists.models import ScrapeMetadata
from scraper.lists.sources.stone_wars import StoneWarsSource
from scraper.models import SourceName
from tests.scraper.conftest import SoupFactory

_SRC = StoneWarsSource

_HEADERS = [
    _SRC.Headers.SETNR_COLUMN,
    _SRC.Headers.NAME_COLUMN,
    _SRC.Headers.RELEASE_COLUMN,
]


# ========
# fixtures
# ========
class TableFactory(Protocol):
    def __call__(self, *rows: str, table_id: str = ..., headers: Sequence[str] = ...) -> str: ...


class RowFactory(Protocol):
    def __call__(self, *cells: str) -> str: ...


@pytest.fixture
def table() -> TableFactory:

    def _make(*rows: str, table_id: str = _SRC.Selectors.TABLE_ID, headers: Sequence[str] = _HEADERS) -> str:
        head = "".join(f"<th>{header}</th>" for header in headers)
        body = "".join(rows)
        return f"<table id={table_id}><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    return _make


@pytest.fixture
def row() -> RowFactory:

    def _make(*cells: str) -> str:
        return "<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>"

    return _make


@pytest.fixture
def past_date() -> str:
    now = datetime.now(tz=UTC) - timedelta(days=31)
    return now.strftime(_SRC.Patterns.DATE_FORMAT)


@pytest.fixture
def future_date() -> str:
    future = datetime.now(tz=UTC) + timedelta(days=31)
    return future.strftime(_SRC.Patterns.DATE_FORMAT)


# ==========================
# `StoneWarsSource._extract`
# ==========================
def test_columns_are_located_by_header_not_position(
    soup: SoupFactory, table: TableFactory, row: RowFactory, past_date: str
) -> None:
    headers = ("Release", "Setnr.", "Name", "Price", "Image")
    markup = table(row(past_date, "75192", "Millennium Falcon", "849.99", "<img/>"), headers=headers)
    result = StoneWarsSource()._extract(soup(markup))

    sets = result.catalog.sets
    assert len(sets) == 1
    assert sets[0].id == "75192"
    assert sets[0].name == "Millennium Falcon"


def test_extract_builds_a_catalog_of_released_sets(
    soup: SoupFactory, table: TableFactory, row: RowFactory, past_date: str
) -> None:
    markup = table(
        row("75192", "Millennium Falcon", past_date),
        row("10179", "Ultimate Collector's Millennium Falcon", past_date),
    )
    result = StoneWarsSource()._extract(soup(markup))

    sets = result.catalog.sets
    assert len(sets) == 2

    s1, s2 = sets[0], sets[1]

    assert s1.id == "75192"
    assert s1.name == "Millennium Falcon"
    assert s1.source == SourceName.STONE_WARS

    assert s2.id == "10179"
    assert s2.name == "Ultimate Collector's Millennium Falcon"
    assert s2.source == SourceName.STONE_WARS

    assert result.metadata == ScrapeMetadata(seen=2, kept=2, skipped=0)


def test_a_missing_table_raises(soup: SoupFactory, table: TableFactory) -> None:
    markup = table(table_id="table_67")
    with pytest.raises(HTMLNodeNotFound):
        _ = StoneWarsSource()._extract(soup(markup))


@pytest.mark.parametrize(("missing"), _HEADERS, ids=["setnr", "name", "release"])
def test_a_missing_header_raises(
    missing: str, soup: SoupFactory, table: TableFactory, row: RowFactory, past_date: str
) -> None:
    headers = [header for header in _HEADERS if header != missing]
    markup = table(row("75192", "Millennium Falcon", past_date), headers=headers)

    with pytest.raises(HTMLNodeNotFound):
        _ = StoneWarsSource()._extract(soup(markup))


@pytest.mark.parametrize(("missing_index"), range(3), ids=["setnr", "name", "release"])
def test_row_with_missing_record_is_skipped(
    missing_index: int, soup: SoupFactory, table: TableFactory, row: RowFactory, past_date: str
) -> None:
    data = ["75192", "Millennium Falcon", past_date]
    markup = table(row(*[field for field in data if field != data[missing_index]]))
    result = StoneWarsSource()._extract(soup(markup))

    assert len(result.catalog.sets) == 0
    assert result.metadata == ScrapeMetadata(seen=1, kept=0, skipped=1)


@pytest.mark.parametrize(
    ("date"),
    [
        "",
        "Jan 2026",
        "2026-01",
        "01-2026",
    ],
    ids=["empty", "month-name", "dash-separated", "reversed"],
)
def test_a_row_with_wrongly_formatted_date_is_skipped(
    date: str, soup: SoupFactory, table: TableFactory, row: RowFactory, future_date: str
) -> None:
    markup = table(row("75192", "Millennium Falcon", date))
    result = StoneWarsSource()._extract(soup(markup))

    assert len(result.catalog.sets) == 0
    assert result.metadata == ScrapeMetadata(seen=1, kept=0, skipped=1)


# ==========================================
# `StoneWarsSource._resolve_release_date`
# ==========================================
@pytest.mark.parametrize(("text"), ["2024, 05", "2024, 5"], ids=["zero-padded", "bare-month"])
def test_release_parses_year_and_month(text: str) -> None:
    assert StoneWarsSource()._resolve_release_date(text) == date(2024, 5, 1)


@pytest.mark.parametrize(
    ("text"),
    ["", "2024", "May 2024", "2024, 13"],
    ids=["empty", "year-only", "month-name", "month-out-of-range"],
)
def test_release_rejects_other_formats(text: str) -> None:
    with pytest.raises(HTMLTextFormatError):
        _ = StoneWarsSource()._resolve_release_date(text)

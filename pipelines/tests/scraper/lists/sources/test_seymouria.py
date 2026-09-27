from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import pytest

from scraper.exceptions import HTMLNodeNotFound, HTMLTextFormatError
from scraper.lists.models import ScrapeMetadata
from scraper.lists.sources.seymouria import SeymouriaBlueprint, SeymouriaLDDSource, SeymouriaLDRSource
from scraper.models import SourceName
from tests.scraper.conftest import SoupFactory


# ========
# fixtures
# ========
class TableFactory(Protocol):
    def __call__(self, *rows: str, table_id: str = ...) -> str: ...


class RowFactory(Protocol):
    def __call__(self, filename: str, href: str = ...) -> str: ...


@pytest.fixture
def table() -> TableFactory:

    def _make(*rows: str, table_id: str = SeymouriaLDRSource.Selectors.TABLE_ID) -> str:
        return f"<table id={table_id}><tbody>{''.join(rows)}</tbody></table>"

    return _make


@pytest.fixture
def row() -> RowFactory:

    def _make(filename: str, href: str = "files/model.ldr") -> str:
        return f'<tr><td>{filename}</td><td><a href="{href}">download</a></td></tr>'

    return _make


# ================================
# `SeymouriaBlueprint._extract`
# ================================
def test_extract_builds_a_catalog_from_the_download_table(
    soup: SoupFactory, table: TableFactory, row: RowFactory
) -> None:
    markup = table(
        row("75192 Millennium Falcon.ldr"),
        row("10179-1_Ultimate_Collectors_Falcon.ldr"),
    )
    result = SeymouriaLDRSource()._extract(soup(markup))

    sets = result.catalog.sets
    assert len(sets) == 2

    s1, s2 = sets[0], sets[1]

    assert s1.id == "75192"
    assert s1.name == "Millennium Falcon"
    assert s1.source == SourceName.SEYMOURIA_LDR

    assert s2.id == "10179-1"
    assert s2.name == "Ultimate Collectors Falcon"
    assert s2.source == SourceName.SEYMOURIA_LDR

    assert result.metadata == ScrapeMetadata(seen=2, kept=2, skipped=0)


@pytest.mark.parametrize(
    ("href", "expected"),
    [
        ("files/75192.ldr", "https://seymouria.pl/Download/files/75192.ldr"),
        ("/dl/75192.ldr", "https://seymouria.pl/dl/75192.ldr"),
        ("https://cdn.example.com/75192.ldr", "https://cdn.example.com/75192.ldr"),
    ],
    ids=["relative", "root-relative", "absolute"],
)
def test_relative_hrefs_are_resolved_against_the_page_url(
    href: str, expected: str, soup: SoupFactory, table: TableFactory, row: RowFactory
) -> None:
    markup = table(row("75192 Millennium Falcon.ldr", href=href))
    result = SeymouriaLDRSource()._extract(soup(markup))

    assert result.catalog.sets[0].url == expected


def test_a_missing_table_raises(soup: SoupFactory, table: TableFactory, row: RowFactory) -> None:
    markup = table(table_id="table_67")
    with pytest.raises(HTMLNodeNotFound):
        _ = SeymouriaLDRSource()._extract(soup(markup))


_INVALID_ROWS: list[Callable[[RowFactory], str]] = [
    lambda row: row("readme.txt"),
    lambda _: "<tr><td>75192 Falcon.ldr</td></tr>",
]


@pytest.mark.parametrize(
    ("make_row"),
    _INVALID_ROWS,
    ids=["unparsable-filename", "no-anchor"],
)
def test_invalid_row_is_skipped(
    make_row: Callable[[RowFactory], str], soup: SoupFactory, table: TableFactory, row: RowFactory
) -> None:
    markup = table(make_row(row))
    result = SeymouriaLDRSource()._extract(soup(markup))

    assert len(result.catalog.sets) == 0
    assert result.metadata == ScrapeMetadata(seen=1, kept=0, skipped=1)


@pytest.mark.parametrize(("source_cls"), [SeymouriaLDRSource, SeymouriaLDDSource], ids=["ldr", "ldd"])
def test_both_sources_extract_alike_and_tag_their_own_name(
    source_cls: type[SeymouriaBlueprint], soup: SoupFactory, table: TableFactory, row: RowFactory
) -> None:
    markup = table(row("75192 Millennium Falcon.ldr", href="files/75192.ldr"))
    result = source_cls()._extract(soup(markup))

    set_overview = result.catalog.sets[0]
    assert set_overview.id == "75192"
    assert set_overview.source == source_cls.NAME
    assert set_overview.url == "https://seymouria.pl/Download/files/75192.ldr"


# ==============================================
# `SeymouriaBlueprint._resolve_set_id_and_name`
# ==============================================
@pytest.mark.parametrize(
    ("filename", "id", "name"),
    [
        ("75192 Millennium Falcon.ldr", "75192", "Millennium Falcon"),
        ("10179-1_Ultimate_Collectors_Falcon.lxf", "10179-1", "Ultimate Collectors Falcon"),
        ("75192   Falcon.ldr", "75192", "Falcon"),
        ("75192 Falcon v2.1.ldr", "75192", "Falcon v2.1"),
    ],
    ids=["spaced", "underscored", "multi-space", "dotted-name"],
)
def test_filename_parses_into_id_and_name(filename: str, id: str, name: str) -> None:
    assert SeymouriaLDRSource()._resolve_set_id_and_name(filename) == (id, name)


@pytest.mark.parametrize(
    ("filename"),
    [
        "",
        "Millennium Falcon.ldr",
        "75192.ldr",
        "75192 Falcon",
    ],
    ids=["empty", "no-set-number", "no-separator", "no-extension"],
)
def test_filename_rejects_other_formats(filename: str) -> None:
    with pytest.raises(HTMLTextFormatError):
        _ = SeymouriaLDRSource()._resolve_set_id_and_name(filename)

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import astuple, dataclass
from datetime import UTC, date, datetime
from typing import ClassVar

from bs4 import BeautifulSoup, Tag
from typing_extensions import override

from scraping.exceptions import HTMLError, HTMLMalformedError, HTMLNodeNotFound, HTMLTextFormatError
from scraping.lists.models import ScrapeMetadata, ScrapeResult
from scraping.lists.source import Source
from scraping.models import (
    SetOverview,
    SourceName,
    convert_results_to_catalog,
)


class StoneWarsSource(Source, register=True):
    """
    Star Wars set index from stonewars.com.
    Is considered as source of truth when other catalogs are compared against it
    """

    NAME: ClassVar[SourceName] = SourceName.STONE_WARS
    URL: ClassVar[str] = "https://stonewars.com/star-wars/all-sets/"

    class Selectors:
        TABLE_ID: ClassVar[str] = "table_1"

    class Headers:
        SETNR_COLUMN: ClassVar[str] = "Setnr."
        NAME_COLUMN: ClassVar[str] = "Name"
        RELEASE_COLUMN: ClassVar[str] = "Release"

    class Patterns:
        DATE_FORMAT: ClassVar[str] = "%Y, %m"

    @dataclass(frozen=True)
    class TableIndices:
        setnr: int
        name: int
        release: int

    @dataclass(frozen=True)
    class SetNodes:
        id: Tag
        name: Tag
        release: Tag

    @override
    def _extract(self, soup: BeautifulSoup) -> ScrapeResult:
        table = self._extract_table(soup)
        rows = self._extract_rows(table)
        indices = self._extract_column_indices(table)
        results, metadata = self._extract_results(rows, indices)
        return ScrapeResult(convert_results_to_catalog(results), metadata)

    def _extract_table(self, soup: BeautifulSoup) -> Tag:
        table_selector = f"table#{self.Selectors.TABLE_ID}"
        table = soup.select_one(table_selector)
        if table is None:
            raise HTMLNodeNotFound(soup, table_selector)

        return table

    def _extract_rows(self, table: Tag) -> Sequence[Tag]:
        rows = table.select("tbody tr")
        self.logger.debug(f"Found {len(rows)} rows in table#{self.Selectors.TABLE_ID}")
        return rows

    def _extract_column_indices(self, table: Tag) -> TableIndices:
        headers = [th.get_text(strip=True) for th in table.select("thead th")]

        setnr_column = self.Headers.SETNR_COLUMN
        if setnr_column not in headers:
            raise HTMLNodeNotFound(table, setnr_column)

        name_column = self.Headers.NAME_COLUMN
        if name_column not in headers:
            raise HTMLNodeNotFound(table, name_column)

        release_column = self.Headers.RELEASE_COLUMN
        if release_column not in headers:
            raise HTMLNodeNotFound(table, release_column)

        return self.TableIndices(
            headers.index(setnr_column),
            headers.index(name_column),
            headers.index(release_column),
        )

    def _extract_nodes(self, row: Tag, indices: TableIndices) -> SetNodes:
        required_cells = max(astuple(indices)) + 1
        cells = row.select("td")
        if len(cells) < required_cells:
            raise HTMLMalformedError(f"Table row does not contain at least {required_cells} columns")

        id_node = cells[indices.setnr]
        name_node = cells[indices.name]
        release_node = cells[indices.release]

        return self.SetNodes(id_node, name_node, release_node)

    def _extract_results(self, rows: Sequence[Tag], indices: TableIndices) -> tuple[list[SetOverview], ScrapeMetadata]:
        results: list[SetOverview] = []
        kept, skipped = 0, 0

        for i, row in enumerate(rows, start=1):
            try:
                nodes = self._extract_nodes(row, indices)
                id = nodes.id.get_text(strip=True)
                name = nodes.name.get_text(strip=True)
                date_str = nodes.release.get_text(strip=True)

                release = self._resolve_release_date(date_str)
                if release > datetime.now(tz=UTC).date():
                    self.logger.debug(f"Skipping set {id!r}: release {date_str!r} is in the future")
                    skipped += 1
                    continue

                result = SetOverview(id=id, source=self.NAME, name=name)
                results.append(result)
                kept += 1

            except HTMLError as e:
                self.logger.debug(f"Row {i}: {e}")
                skipped += 1

        scrape_metadata = ScrapeMetadata(seen=kept + skipped, kept=kept, skipped=skipped)
        return results, scrape_metadata

    def _resolve_release_date(self, text: str) -> date:
        try:
            return datetime.strptime(text, self.Patterns.DATE_FORMAT).replace(tzinfo=UTC).date()
        except ValueError:
            raise HTMLTextFormatError(f"Release {text!r} does not match the '<year>, <month>' format") from None

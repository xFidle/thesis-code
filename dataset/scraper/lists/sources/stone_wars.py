from __future__ import annotations

from collections.abc import Iterator
from dataclasses import astuple, dataclass
from datetime import UTC, date, datetime
from typing import ClassVar, override

from bs4 import BeautifulSoup, Tag

from scraper.lists.exceptions import HTMLError, HTMLMalformedError, HTMLNodeNotFound, HTMLTextFormatError
from scraper.lists.models import ScrapeMetadata, ScrapeResult
from scraper.lists.source import Source
from scraper.models import (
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
        SETNR_COLUMN: ClassVar[str] = "Setnr."
        NAME_COLUMN: ClassVar[str] = "Name"
        RELEASE_COLUMN: ClassVar[str] = "Release"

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
        indices = self._extract_column_indices(table)
        nodes = self._extract_nodes(table, indices)
        results, metadata = self._extract_results(nodes)
        return ScrapeResult(convert_results_to_catalog(results), metadata)

    def _extract_table(self, soup: BeautifulSoup) -> Tag:
        table_selector = f"table#{self.Selectors.TABLE_ID}"
        table = soup.select_one(table_selector)
        if table is None:
            raise HTMLNodeNotFound(soup, table_selector)

        return table

    def _extract_column_indices(self, table: Tag) -> TableIndices:
        headers = [th.get_text(strip=True) for th in table.select("thead th")]

        setnr_column = self.Selectors.SETNR_COLUMN
        if setnr_column not in headers:
            raise HTMLNodeNotFound(table, setnr_column)

        name_column = self.Selectors.NAME_COLUMN
        if name_column not in headers:
            raise HTMLNodeNotFound(table, name_column)

        release_column = self.Selectors.RELEASE_COLUMN
        if release_column not in headers:
            raise HTMLNodeNotFound(table, release_column)

        return self.TableIndices(
            headers.index(setnr_column),
            headers.index(name_column),
            headers.index(release_column),
        )

    def _extract_nodes(self, table: Tag, indices: TableIndices) -> Iterator[SetNodes]:
        rows = table.select("tbody tr")
        self.logger.debug(f"Found {len(rows)} rows in table#{self.Selectors.TABLE_ID}")

        required_cells = max(astuple(indices)) + 1
        for i, row in enumerate(rows, start=1):
            cells = row.select("td")
            if len(cells) < required_cells:
                raise HTMLMalformedError(f"Table row {i} does not contain at least {required_cells} columns")

            id_node = cells[indices.setnr]
            name_node = cells[indices.name]
            release_node = cells[indices.release]

            yield self.SetNodes(id_node, name_node, release_node)

    def _extract_results(self, set_nodes: Iterator[SetNodes]) -> tuple[list[SetOverview], ScrapeMetadata]:
        results: list[SetOverview] = []
        kept = 0
        skipped = 0

        for row, nodes in enumerate(set_nodes, start=1):
            try:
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
                self.logger.debug(f"Row {row}: {e}")
                skipped += 1

        scrape_metadata = ScrapeMetadata(seen=kept + skipped, kept=kept, skipped=skipped)
        return results, scrape_metadata

    def _resolve_release_date(self, text: str) -> date:
        release_pattern = "%Y, %m"

        try:
            return datetime.strptime(text, release_pattern).replace(tzinfo=UTC).date()
        except ValueError:
            raise HTMLTextFormatError(f"Release {text!r} does not match the '<year>, <month>' format") from None

from __future__ import annotations

from dataclasses import astuple, dataclass
from datetime import date, datetime
from tarfile import ExtractError
from typing import Iterator, override

import requests
from bs4 import BeautifulSoup, Tag

from scraper.exceptions import MalforemdHTML, ResourceNotFoundError
from scraper.lists.source import Source
from scraper.models import SetOverview, SetsCatalog, SourceName, convert_results_to_catalog


class StoneWarsSource(Source, register=True):
    """
    Star Wars set index from stonewars.com.
    Is considered as source of truth when other catalogs are compared against it
    """

    NAME = SourceName.STONE_WARS
    URL = "https://stonewars.com/star-wars/all-sets/"

    class Selectors:
        TABLE_ID = "table_1"
        SETNR_COLUMN = "Setnr."
        NAME_COLUMN = "Name"
        RELEASE_COLUMN = "Release"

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
    def _extract(self, soup: BeautifulSoup) -> SetsCatalog:
        table = self._extract_table(soup)
        indices = self._extract_column_indices(table)
        nodes = self._extract_nodes(table, indices)
        results = self._extract_results(nodes)
        return convert_results_to_catalog(results)

    def _extract_table(self, soup: BeautifulSoup) -> Tag:
        table_selector = f"table#{self.Selectors.TABLE_ID}"
        table = soup.select_one(table_selector)
        if table is None:
            raise ResourceNotFoundError(soup, table_selector)

        return table

    def _extract_column_indices(self, table: Tag) -> TableIndices:
        headers = [th.get_text(strip=True) for th in table.select("thead th")]

        setnr_column = self.Selectors.SETNR_COLUMN
        if setnr_column not in headers:
            raise ResourceNotFoundError(table, setnr_column)

        name_column = self.Selectors.NAME_COLUMN
        if name_column not in headers:
            raise ResourceNotFoundError(table, name_column)

        release_column = self.Selectors.RELEASE_COLUMN
        if release_column not in headers:
            raise ResourceNotFoundError(table, release_column)

        return self.TableIndices(
            headers.index(setnr_column),
            headers.index(name_column),
            headers.index(release_column),
        )

    def _extract_nodes(self, table: Tag, indices: TableIndices) -> Iterator[SetNodes]:
        rows = table.select("tbody tr")
        self.logger.info(f"Found {len(rows)} rows in table#{self.Selectors.TABLE_ID}")

        required_cells = max(astuple(indices)) + 1
        for i, row in enumerate(rows, start=1):
            cells = row.select("td")
            if len(cells) < required_cells:
                raise MalforemdHTML(f"Table row {i} does not contain at least {required_cells} columns")

            id_node = cells[indices.setnr]
            name_node = cells[indices.name]
            release_node = cells[indices.release]

            yield self.SetNodes(id_node, name_node, release_node)

    def _extract_results(self, set_nodes: Iterator[SetNodes]) -> list[SetOverview]:
        results: list[SetOverview] = []
        for nodes in set_nodes:
            try:
                id = nodes.id.get_text(strip=True)
                name = nodes.name.get_text(strip=True)

                try:
                    date_str = nodes.release.get_text(strip=True)
                    d = datetime.strptime(date_str, "%Y, %m").date()
                    if d > date.today():
                        self.logger.warning(f"Date {d.strftime('%Y, %m')!r} for set {id!r} is in future")
                        continue

                except ValueError as e:
                    self.logger.warning(f"Date for set {id!r} set is invalid: {e}")
                    continue

                result = SetOverview(id=id, source=self.NAME, name=name)
                results.append(result)

            except MalforemdHTML as e:
                self.logger.warning(f"Failed to extract results: {e}")

        return results

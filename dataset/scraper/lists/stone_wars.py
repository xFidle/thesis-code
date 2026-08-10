from __future__ import annotations

from typing import Iterator, override

import requests
from bs4 import BeautifulSoup, Tag

from scraper.exceptions import ResourceNotFoundError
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

    @override
    def scrape(self, session: requests.Session) -> SetsCatalog:
        soup = self._get_soup(session)
        return self.extract(soup)

    def extract(self, soup: BeautifulSoup) -> SetsCatalog:
        table = self._extract_table(soup)
        indices = self._extract_column_indices(table)
        rows = self._extract_rows(table)
        results = self._extract_results(rows, indices)
        return convert_results_to_catalog(results)

    def _extract_table(self, soup: BeautifulSoup) -> Tag:
        table_selector = f"table#{self.Selectors.TABLE_ID}"
        table = soup.select_one(table_selector)
        if table is None:
            raise ResourceNotFoundError(soup, table_selector)

        return table

    def _extract_column_indices(self, table: Tag) -> tuple[int, int]:
        headers = [th.get_text(strip=True) for th in table.select("thead th")]

        setnr_column = self.Selectors.SETNR_COLUMN
        if setnr_column not in headers:
            raise ResourceNotFoundError(table, setnr_column)

        name_column = self.Selectors.NAME_COLUMN
        if name_column not in headers:
            raise ResourceNotFoundError(table, name_column)

        return headers.index(setnr_column), headers.index(name_column)

    def _extract_rows(self, table: Tag) -> Iterator[Tag]:
        rows = table.select("tbody tr")
        self.logger.info(f"Found {len(rows)} rows in table#{self.Selectors.TABLE_ID}")
        for row in rows:
            yield row

    def _extract_results(self, rows: Iterator[Tag], indices: tuple[int, int]) -> list[SetOverview]:
        setnr_index, name_index = indices
        table_id = self.Selectors.TABLE_ID
        required_cells = max(setnr_index, name_index) + 1

        results: list[SetOverview] = []
        for number, row in enumerate(rows, start=1):
            cells = row.select("td")
            if len(cells) < required_cells:
                self.logger.warning(
                    f"Skipping malformed row {number} of table#{table_id}: "
                    f"has {len(cells)} cells, needs {required_cells}"
                )
                continue

            id = cells[setnr_index].get_text(strip=True)
            name = cells[name_index].get_text(strip=True)
            result = SetOverview(id=id, source=self.NAME, name=name)
            results.append(result)

        return results

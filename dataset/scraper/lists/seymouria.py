from __future__ import annotations

import logging
import re
from typing import ClassVar, Iterator, override
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup, Tag

from scraper.exceptions import ExtractionError, ResourceNotFoundError
from scraper.lists.source import Source
from scraper.models import SetOverview, SetsCatalog, SourceName, convert_results_to_catalog


class SeymouriaBlueprint(Source, register=False):
    """
    Shared extraction logic for seymouria download tables.
    Scrapes every listed set, with no Star Wars filtering.
    """

    class Selectors:
        TABLE_ID: ClassVar[str]

    def extract(self, soup: BeautifulSoup, domain: str) -> SetsCatalog:
        table = self._extract_table(soup)
        rows = self._extract_rows(table)
        results = self._extract_results(rows, domain)
        return convert_results_to_catalog(results)

    def _extract_table(self, soup: BeautifulSoup) -> Tag:
        table_selector = f"table#{self.Selectors.TABLE_ID}"
        table = soup.select_one(table_selector)
        if table is None:
            raise ResourceNotFoundError(soup, table_selector)
        return table

    def _extract_rows(self, table: Tag) -> Iterator[Tag]:
        rows = table.select("tbody tr")
        self.logger.info(f"Found {len(rows)} rows in table#{self.Selectors.TABLE_ID}")
        for row in rows:
            yield row

    def _extract_results(self, rows: Iterator[Tag], domain: str) -> list[SetOverview]:
        table_id = self.Selectors.TABLE_ID
        results: list[SetOverview] = []
        for number, row in enumerate(rows, start=1):
            cell = row.select_one("td")
            if cell is None:
                self.logger.warning(f"Skipping malformed row {number} of table#{table_id}: has no cells")
                continue

            try:
                cell_text = cell.get_text(strip=True)

                id, name = self._find_set_id_and_name(cell_text)
                url = self._find_set_url(cell, domain)

                result = SetOverview(id=id, name=name, source=self.NAME, url=url)
                results.append(result)
            except ExtractionError as e:
                self.logger.warning(f"Failed to extract results: {e}")

        return results

    def _find_set_id_and_name(self, filename: str) -> tuple[str, str]:
        filename_pattern = r"^(\d+(?:-\d+)?)[\s_]+(.+)\.[A-Za-z0-9]+$"
        match = re.match(filename_pattern, filename)
        if match is None:
            raise ExtractionError(
                f"Filename {filename!r} does not match the '<set-number> <set-name>.<extension>' format"
            )

        id, name = match.group(1), match.group(2)
        return id, name.replace("_", " ").strip()

    def _find_set_url(self, cell: Tag, domain: str) -> str | None:
        anchor = cell.select_one("a[href]")
        if anchor is None:
            self.logger.warning(f"Cell {cell.get_text(strip=True)!r} holds no download link")
            return None

        return urljoin(domain, str(anchor.get("href")))


class SeymouriaLDRSource(SeymouriaBlueprint, register=True):
    """LEGO sets recreated in LDraw, scraped from the seymouria download table."""

    NAME = SourceName.SEYMOURIA_LDR
    URL = "https://seymouria.pl/Download/official-lego-sets-ldr.php"

    class Selectors(SeymouriaBlueprint.Selectors):
        TABLE_ID = "Extension2"

    @override
    def scrape(self, session: requests.Session) -> SetsCatalog:
        soup = self._get_soup(session)
        return super().extract(soup, self.URL)


class SeymouriaLDDSource(SeymouriaBlueprint, register=True):
    """LEGO sets recreated in LDD, scraped from the seymouria download table."""

    NAME = SourceName.SEYMOURIA_LDD
    URL = "https://seymouria.pl/Download/official-lego-sets-lxf.php"

    class Selectors(SeymouriaBlueprint.Selectors):
        TABLE_ID = "Extension2"

    @override
    def scrape(self, session: requests.Session) -> SetsCatalog:
        soup = self._get_soup(session)
        return super().extract(soup, self.URL)

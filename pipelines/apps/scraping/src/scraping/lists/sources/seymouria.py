from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag
from typing_extensions import override

from scraping.exceptions import HTMLError, HTMLNodeNotFound, HTMLTextFormatError
from scraping.lists.models import ScrapeMetadata, ScrapeResult
from scraping.lists.source import Source
from scraping.models import (
    SetOverview,
    SourceName,
    convert_results_to_catalog,
)


class SeymouriaBlueprint(Source, register=False):
    """
    Shared extraction logic for seymouria download tables.
    Scrapes every listed set, with no Star Wars filtering.
    """

    class Selectors:
        TABLE_ID: ClassVar[str]

    class Patterns:
        FILENAME: ClassVar[str] = r"^(\d+(?:-\d+)?)[\s_]+(.+)\.[A-Za-z0-9]+$"

    @dataclass(frozen=True)
    class SetNodes:
        id_name: Tag
        url: Tag

    def _extract_with_params(self, soup: BeautifulSoup, domain: str) -> ScrapeResult:
        rows = self._extract_rows(soup)
        results, metadata = self._extract_results(rows, domain)
        return ScrapeResult(convert_results_to_catalog(results), metadata)

    def _extract_rows(self, soup: BeautifulSoup) -> Sequence[Tag]:
        table_selector = f"table#{self.Selectors.TABLE_ID}"
        table = soup.select_one(table_selector)
        if table is None:
            raise HTMLNodeNotFound(soup, table_selector)

        rows = table.select("tbody tr")
        self.logger.debug(f"Found {len(rows)} rows in table#{self.Selectors.TABLE_ID}")

        return rows

    def _extract_nodes(self, row: Tag) -> SetNodes:
        td_selector = "td"
        filename_node = row.select_one(td_selector)
        if filename_node is None:
            raise HTMLNodeNotFound(row, td_selector)

        anchor_selector = "a[href]"
        url_node = row.select_one(anchor_selector)
        if url_node is None:
            raise HTMLNodeNotFound(filename_node, anchor_selector)

        return self.SetNodes(filename_node, url_node)

    def _extract_results(self, rows: Sequence[Tag], domain: str) -> tuple[list[SetOverview], ScrapeMetadata]:
        results: list[SetOverview] = []
        kept, skipped = 0, 0

        for i, row in enumerate(rows, start=1):
            try:
                nodes = self._extract_nodes(row)
                id_name_text = nodes.id_name.get_text(strip=True)

                id, name = self._resolve_set_id_and_name(id_name_text)
                url = urljoin(domain, str(nodes.url.get("href")))

                result = SetOverview(id=id, name=name, source=self.NAME, url=url)
                results.append(result)
                kept += 1

            except HTMLError as e:
                self.logger.debug(f"Row {i}: {e}")
                skipped += 1

        scrape_metadata = ScrapeMetadata(seen=kept + skipped, kept=kept, skipped=skipped)
        return results, scrape_metadata

    def _resolve_set_id_and_name(self, filename: str) -> tuple[str, str]:
        match = re.match(self.Patterns.FILENAME, filename)
        if match is None:
            raise HTMLTextFormatError(
                f"Filename {filename!r} does not match the '<set-number> <set-name>.<extension>' format"
            )

        id, name = match.group(1), match.group(2)
        return id, name.replace("_", " ").strip()


class SeymouriaLDRSource(SeymouriaBlueprint, register=True):
    """LEGO sets recreated in LDraw, scraped from the seymouria download table."""

    NAME: ClassVar[SourceName] = SourceName.SEYMOURIA_LDR
    URL: ClassVar[str] = "https://seymouria.pl/Download/official-lego-sets-ldr.php"

    class Selectors(SeymouriaBlueprint.Selectors):
        TABLE_ID: ClassVar[str] = "Extension2"

    @override
    def _extract(self, soup: BeautifulSoup) -> ScrapeResult:
        return super()._extract_with_params(soup, domain=self.URL)


class SeymouriaLDDSource(SeymouriaBlueprint, register=True):
    """LEGO sets recreated in LDD, scraped from the seymouria download table."""

    NAME: ClassVar[SourceName] = SourceName.SEYMOURIA_LDD
    URL: ClassVar[str] = "https://seymouria.pl/Download/official-lego-sets-lxf.php"

    class Selectors(SeymouriaBlueprint.Selectors):
        TABLE_ID: ClassVar[str] = "Extension2"

    @override
    def _extract(self, soup: BeautifulSoup) -> ScrapeResult:
        return super()._extract_with_params(soup, domain=self.URL)

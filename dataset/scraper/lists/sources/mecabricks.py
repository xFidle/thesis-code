from __future__ import annotations

import itertools
import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import ClassVar, override

import requests
from bs4 import BeautifulSoup, Tag

from scraper.exceptions import HTMLError, HTMLMalformedError, HTMLNodeNotFound, HTMLTextFormatError
from scraper.lists.models import ScrapeMetadata, ScrapeResult
from scraper.lists.source import Source
from scraper.models import (
    SetOverview,
    SourceName,
    convert_results_to_catalog,
)


class MecabricksSource(Source, register=True):
    """Star Wars sets recreated in Mecabricks, scraped from the official website library."""

    NAME: ClassVar[SourceName] = SourceName.MECABRICKS
    URL: ClassVar[str] = "https://www.mecabricks.com/en/library/sets/star-wars?page={page}"

    class Config:
        MAX_CONCURRENCY: ClassVar[int] = 8

    class Selectors:
        LIST_ID: ClassVar[str] = "models-grid"
        ID_CLASS: ClassVar[str] = "reference"
        TITLE_CLASS: ClassVar[str] = "title"

    class Patterns:
        SET_NUMBER: ClassVar[str] = r"^(\d+)(?:\s*-\s*\d+)?$"

    @dataclass(frozen=True)
    class SetNodes:
        id: Tag
        name_url: Tag

    @override
    def _soups(self, session: requests.Session) -> Iterator[BeautifulSoup]:
        with ThreadPoolExecutor(max_workers=self.Config.MAX_CONCURRENCY) as pool:
            for first in itertools.count(1, self.Config.MAX_CONCURRENCY):
                pages = range(first, first + self.Config.MAX_CONCURRENCY)

                def fetch(page: int, session: requests.Session = session) -> BeautifulSoup:
                    return self._get_soup(session, page=str(page))

                soups = pool.map(fetch, pages)
                for page, soup in zip(pages, soups):
                    list = self._extract_list(soup)
                    n = len(list.find_all(recursive=False))
                    if n == 0:
                        self.logger.debug(f"Finished scraping at {self.display_url(page - 1)!r}")
                        return

                    self.logger.debug(f"Found {n} sets on page {self.display_url(page)!r}")
                    yield soup

    @override
    def _extract(self, soup: BeautifulSoup) -> ScrapeResult:
        list = self._extract_list(soup)
        records = self._extract_nodes(list)
        results, metadata = self._extract_results(records)
        return ScrapeResult(convert_results_to_catalog(results), metadata)

    def display_url(self, page: int) -> str:
        return self.URL.format(page=page)

    def _extract_list(self, soup: BeautifulSoup) -> Tag:
        list_selector = f"ul#{self.Selectors.LIST_ID}"
        list = soup.select_one(list_selector)
        if list is None:
            raise HTMLNodeNotFound(soup, list_selector)
        return list

    def _extract_nodes(self, list: Tag) -> Iterator[SetNodes]:
        records = list.select("li")
        for record in records:
            id_selector = self.Selectors.ID_CLASS
            id_node = self._select_exactly_one(record, f"div.{id_selector}")

            title_selector = self.Selectors.TITLE_CLASS
            title_node = self._select_exactly_one(record, f"div.{title_selector}")

            anchor_selector = "a[href]"
            name_url_node = self._select_exactly_one(title_node, anchor_selector)

            yield self.SetNodes(id=id_node, name_url=name_url_node)

    def _extract_results(self, set_nodes: Iterator[SetNodes]) -> tuple[list[SetOverview], ScrapeMetadata]:
        results: list[SetOverview] = []
        kept = 0
        skipped = 0

        for row, nodes in enumerate(set_nodes, start=1):
            try:
                id_text = nodes.id.get_text(strip=True)

                id = self._resolve_set_id(id_text)
                name = nodes.name_url.get_text(strip=True)
                url = str(nodes.name_url.get("href"))

                result = SetOverview(id=id, name=name, source=self.NAME, url=url.replace("models", "workshop"))
                results.append(result)
                kept += 1

            except HTMLError as e:
                self.logger.debug(f"Row {row}: {e}")
                skipped += 1

        scrape_metadata = ScrapeMetadata(seen=kept + skipped, kept=kept, skipped=skipped)
        return results, scrape_metadata

    def _select_exactly_one(self, scope: Tag, selector: str) -> Tag:
        nodes = scope.select(selector)
        if not nodes:
            raise HTMLNodeNotFound(scope, selector)
        if (n := len(nodes)) > 1:
            raise HTMLMalformedError(f"Expected exactly one {selector!r}, found {n}")
        return nodes[0]

    def _resolve_set_id(self, text: str) -> str:
        match = re.match(self.Patterns.SET_NUMBER, text)
        if match is None:
            raise HTMLTextFormatError(f"Reference {text!r} does not match the '<number>[-<variant>]' format")

        return match.group(1)

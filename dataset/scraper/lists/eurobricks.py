from __future__ import annotations

import logging
import re
from typing import ClassVar, Iterator, override

import requests
from bs4 import BeautifulSoup, Tag

from scraper.exceptions import ExtractionError, ResourceNotFoundError
from scraper.lists.source import Source
from scraper.models import SetOverview, SetsCatalog, SourceName, convert_results_to_catalog


class EurobricksBlueprint(Source, register=False):
    """Shared extraction logic for Eurobricks key-topic posts that list sets as forum-comment paragraphs."""

    class Selectors:
        COMMENT_IDS: ClassVar[list[str]]
        HEADER_PATTERN: ClassVar[str]

    def extract(self, soup: BeautifulSoup) -> SetsCatalog:
        comments = self._extract_comments(soup)
        paragraphs = self._extract_paragraphs(comments)
        anchors = self._extract_anchors(paragraphs)
        results = self._extract_results(anchors)
        return convert_results_to_catalog(results)

    def _extract_comments(self, soup: BeautifulSoup) -> Iterator[Tag]:
        for id in self.Selectors.COMMENT_IDS:
            commment_selector = f"div#{id}"
            comment = soup.select_one(commment_selector)
            if comment is None:
                raise ResourceNotFoundError(soup, commment_selector)
            yield comment

    def _extract_paragraphs(self, comments: Iterator[Tag]) -> Iterator[Tag]:
        header_pattern = self.Selectors.HEADER_PATTERN
        for comment in comments:
            ps = comment.select("p")
            for paragraph in ps:
                search = paragraph
                while True:
                    first_child = search.find(True, recursive=False)
                    if first_child is None or first_child.name != "br":
                        break
                    search = first_child

                if first_child is None or first_child.name != "strong":
                    continue

                header = first_child.get_text(strip=True)
                if header_pattern not in header:
                    continue

                yield paragraph

    def _extract_anchors(self, paragraphs: Iterator[Tag]) -> Iterator[Tag]:
        for paragraph in paragraphs:
            strong = paragraph.find("strong")
            assert strong is not None

            header = strong.get_text(strip=True)
            assert header is not None

            anchors = paragraph.select("a[href]")
            self.logger.info(f"Found {len(anchors)} sets under paragraph {header!r}")
            for anchor in anchors:
                yield anchor

    def _extract_results(self, anchors: Iterator[Tag]) -> list[SetOverview]:
        results: list[SetOverview] = []
        for anchor in anchors:
            try:
                id = self._find_set_id(anchor)
                name = self._find_set_name(anchor)
                url = self._find_set_url(anchor)
                result = SetOverview(id=id, name=name, source=self.NAME, url=url)
                results.append(result)
            except ExtractionError as e:
                self.logger.warning(f"Failed to extract results: {e}")

        return results

    def _find_set_id(self, anchor: Tag) -> str:
        set_number_pattern = r"^\d+(?:-\d+)?$"

        id = anchor.get_text(strip=True)
        if not re.match(set_number_pattern, id):
            raise ExtractionError(f"Anchor text {id!r} is not a set number")

        return id

    def _find_set_name(self, anchor: Tag) -> str:
        set_name_pattern = r"^-\s*(.+?)\s*-\s*by\s*$"
        anchor_text = anchor.get_text(strip=True)

        sibling = anchor.next_sibling
        if sibling is None:
            raise ExtractionError(f"Anchor {anchor_text!r} is not followed by a name")

        name = str(sibling).strip()
        match = re.match(set_name_pattern, name)
        if match is None:
            raise ExtractionError(
                f"Set name {name!r} under anchor {anchor!r} does not match the '- <name> - by' format"
            )

        return match.group(1)

    def _find_set_url(self, anchor: Tag) -> str:
        assert anchor.has_attr("href")
        return str(anchor.get("href"))


class EurobricksLDRSource(EurobricksBlueprint, register=True):
    """Star Wars sets recreated in LDraw, from the Eurobricks 'made in LDraw' key topic."""

    NAME = SourceName.EUROBRICKS_LDR
    URL = "https://www.eurobricks.com/forum/forums/topic/48285-key-topic-official-lego-sets-made-in-ldraw/"

    class Selectors(EurobricksBlueprint.Selectors):
        COMMENT_IDS = ["comment-849700_wrap", "comment-850037_wrap"]
        HEADER_PATTERN = "Star Wars"

    @override
    def scrape(self, session: requests.Session) -> SetsCatalog:
        soup = self._get_soup(session)
        return super().extract(soup)

    @override
    def _get_soup(self, session: requests.Session) -> BeautifulSoup:
        response = session.get(self.URL)
        response.raise_for_status()

        token = "[newline]"
        lines: list[str] = []
        for line in response.text.splitlines():
            stripped = line.lstrip(" \t")
            indent = line[: len(line) - len(stripped)]
            if stripped.startswith(token):
                stripped = "</p><p>" + stripped.removeprefix(token)
            lines.append(indent + stripped.replace(token, "<br>"))

        html = "\n".join(lines)
        soup = BeautifulSoup(html, "lxml")

        return soup


class EurobricksLDDSource(EurobricksBlueprint, register=True):
    """Star Wars sets recreated in LDD, from the Eurobricks 'made in LDD' key topic."""

    NAME = SourceName.EUROBRICKS_LDD
    URL = "https://www.eurobricks.com/forum/forums/topic/41226-key-topic-official-lego-sets-made-in-ldd/"

    class Selectors(EurobricksBlueprint.Selectors):
        COMMENT_IDS = ["comment-722512_wrap", "comment-722523_wrap", "comment-722547_wrap", "comment-727293_wrap"]
        HEADER_PATTERN = "Star Wars"

    @override
    def scrape(self, session: requests.Session) -> SetsCatalog:
        soup = self._get_soup(session)
        return super().extract(soup)

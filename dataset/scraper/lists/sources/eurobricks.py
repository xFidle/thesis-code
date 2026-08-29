from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import ClassVar, override

import requests
from bs4 import BeautifulSoup, Tag
from bs4.element import PageElement

from scraper.exceptions import HTMLError, HTMLMalformedError, HTMLNodeNotFound, HTMLTextFormatError
from scraper.lists.models import ScrapeMetadata, ScrapeResult
from scraper.lists.source import Source
from scraper.models import (
    SetOverview,
    SourceName,
    convert_results_to_catalog,
)


class EurobricksBlueprint(Source, register=False):
    """Shared extraction logic for Eurobricks key-topic posts that list sets as forum-comment paragraphs."""

    class Selectors:
        COMMENT_IDS: ClassVar[list[str]]
        HEADER_PATTERN: ClassVar[str]

    class Patterns:
        SET_NUMBER: ClassVar[str] = r"^\d+(?:-\d+)?$"
        SET_NAME: ClassVar[str] = r"^-\s*(.+?)\s*-\s*by\s*$"

    @dataclass(frozen=True)
    class SetNodes:
        name: PageElement
        url_id: Tag

    @override
    def _extract(self, soup: BeautifulSoup) -> ScrapeResult:
        comments = self._extract_comments(soup)
        paragraphs = self._extract_paragraphs(comments)
        anchors = self._extract_nodes(paragraphs)
        results, metadata = self._extract_results(anchors)
        return ScrapeResult(convert_results_to_catalog(results), metadata)

    def _extract_comments(self, soup: BeautifulSoup) -> Iterator[Tag]:
        for id in self.Selectors.COMMENT_IDS:
            commment_selector = f"div#{id}"
            comment = soup.select_one(commment_selector)
            if comment is None:
                raise HTMLNodeNotFound(soup, commment_selector)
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

    def _extract_nodes(self, paragraphs: Iterator[Tag]) -> Iterator[SetNodes]:
        for paragraph in paragraphs:
            strong = paragraph.find("strong")
            assert strong is not None

            header = strong.get_text(strip=True)
            assert header is not None

            anchors = paragraph.select("a[href]")
            self.logger.debug(f"Found {len(anchors)} sets under paragraph {header!r}")

            for anchor in anchors:
                sibling = anchor.next_sibling
                if sibling is None:
                    raise HTMLMalformedError(f"Anchor {anchor.get_text(strip=True)!r} is not followed by a name")

                yield self.SetNodes(name=sibling, url_id=anchor)

    def _extract_results(self, set_nodes: Iterator[SetNodes]) -> tuple[list[SetOverview], ScrapeMetadata]:
        results: list[SetOverview] = []
        kept, skipped = 0, 0

        for row, nodes in enumerate(set_nodes, start=1):
            try:
                id_text = nodes.url_id.get_text(strip=True)
                name_text = str(nodes.name).strip()

                id = self._resolve_set_id(id_text)
                name = self._resolve_set_name(name_text)

                url = str(nodes.url_id.get("href"))
                result = SetOverview(id=id, name=name, source=self.NAME, url=url)
                results.append(result)
                kept += 1

            except HTMLError as e:
                self.logger.debug(f"Row {row}: {e}")
                skipped += 1

        scrape_metadata = ScrapeMetadata(seen=kept + skipped, kept=kept, skipped=skipped)
        return results, scrape_metadata

    def _resolve_set_id(self, text: str) -> str:
        if not re.match(self.Patterns.SET_NUMBER, text):
            raise HTMLTextFormatError(f"Anchor text {text!r} is not a set number")

        return text

    def _resolve_set_name(self, text: str) -> str:
        match = re.match(self.Patterns.SET_NAME, text)
        if match is None:
            raise HTMLTextFormatError(f"Set name {text!r} does not match the '- <name> - by' format")

        return match.group(1)


class EurobricksLDRSource(EurobricksBlueprint, register=True):
    """Star Wars sets recreated in LDraw, scraped from the Eurobricks 'made in LDraw' key topic."""

    NAME: ClassVar[SourceName] = SourceName.EUROBRICKS_LDR
    URL: ClassVar[str] = (
        "https://www.eurobricks.com/forum/forums/topic/48285-key-topic-official-lego-sets-made-in-ldraw/"
    )

    class Selectors(EurobricksBlueprint.Selectors):
        COMMENT_IDS: ClassVar[list[str]] = ["comment-849700_wrap", "comment-850037_wrap"]
        HEADER_PATTERN: ClassVar[str] = "Star Wars"

    @override
    def _get_soup(self, session: requests.Session, **kwargs: str) -> BeautifulSoup:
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
    """Star Wars sets recreated in LDD, scraped from the Eurobricks 'made in LDD' key topic."""

    NAME: ClassVar[SourceName] = SourceName.EUROBRICKS_LDD
    URL: ClassVar[str] = "https://www.eurobricks.com/forum/forums/topic/41226-key-topic-official-lego-sets-made-in-ldd/"

    class Selectors(EurobricksBlueprint.Selectors):
        COMMENT_IDS: ClassVar[list[str]] = [
            "comment-722512_wrap",
            "comment-722523_wrap",
            "comment-722547_wrap",
            "comment-727293_wrap",
        ]
        HEADER_PATTERN: ClassVar[str] = "Star Wars"

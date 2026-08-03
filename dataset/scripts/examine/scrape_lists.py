from __future__ import annotations

import argparse
import enum
import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, Iterator, overload, override

import requests
from bs4 import BeautifulSoup, Tag

import scripts.common.logger  # noqa: F401
from scripts.examine.exception import ExtractionError, ResourceNotFoundError, ScrapeError

_SOURCES: dict[str, type[Source]] = {}
_ALL = "ALL"

logger = logging.getLogger(__name__)


class SourceName(StrEnum):
    LDR = "LDR"
    LDD = "LDD"
    STONE_WARS = "STONE_WARS"


@dataclass
class ScrapeResult:
    id: str
    name: str
    url: str | None = None


class Source(ABC):
    NAME: ClassVar[SourceName]
    URL: ClassVar[str]

    def __init_subclass__(cls, register: bool = True, **kw: dict[str, Any]) -> None:
        super().__init_subclass__(**kw)
        if register:
            _SOURCES[cls.NAME] = cls
            cls.logger = logging.LoggerAdapter(logger, {"scope": cls.NAME})

    def _get_soup(self, session: requests.Session) -> BeautifulSoup:
        response = session.get(self.URL)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "lxml")
        return soup

    @abstractmethod
    def scrape(self, session: requests.Session) -> list[ScrapeResult]: ...


class EurobricksBlueprint:
    logger: logging.Logger

    class Selectors:
        COMMENT_IDS: ClassVar[list[str]]
        HEADER_PATTERN: ClassVar[str]

    def extract(self, soup: BeautifulSoup) -> list[ScrapeResult]:
        comments = self._extract_comments(soup)
        paragraphs = self._extract_paragraphs(comments)
        anchors = self._extract_anchors(paragraphs)
        results = self._extract_results(anchors)
        return results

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

    def _extract_results(self, anchors: Iterator[Tag]) -> list[ScrapeResult]:
        results: list[ScrapeResult] = []
        for anchor in anchors:
            try:
                id = self._find_set_id(anchor)
                name = self._find_set_name(anchor)
                url = self._find_set_url(anchor)
                result = ScrapeResult(id=id, name=name, url=url)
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


class LDRSource(Source, EurobricksBlueprint, register=True):
    NAME = SourceName.LDR
    URL = "https://www.eurobricks.com/forum/forums/topic/48285-key-topic-official-lego-sets-made-in-ldraw/"

    class Selectors(EurobricksBlueprint.Selectors):
        COMMENT_IDS = ["comment-849700_wrap", "comment-850037_wrap"]
        HEADER_PATTERN = "Star Wars"

    @override
    def scrape(self, session: requests.Session) -> list[ScrapeResult]:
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


class LDDSource(Source, EurobricksBlueprint, register=True):
    NAME = SourceName.LDD
    URL = "https://www.eurobricks.com/forum/forums/topic/41226-key-topic-official-lego-sets-made-in-ldd/"

    class Selectors(EurobricksBlueprint.Selectors):
        COMMENT_IDS = ["comment-722512_wrap", "comment-722523_wrap", "comment-722547_wrap", "comment-727293_wrap"]
        HEADER_PATTERN = "Star Wars"

    @override
    def scrape(self, session: requests.Session) -> list[ScrapeResult]:
        soup = self._get_soup(session)
        return super().extract(soup)


class StoneWarsSource(Source, register=True):
    NAME = SourceName.STONE_WARS
    URL = "https://stonewars.com/star-wars/all-sets/"
    REGISTER = True

    class Selectors:
        TABLE_ID = "table_1"
        SETNR_COLUMN = "Setnr."
        NAME_COLUMN = "Name"

    @override
    def scrape(self, session: requests.Session) -> list[ScrapeResult]:
        soup = self._get_soup(session)
        table = self._extract_table(soup)
        indices = self._extract_column_indices(table)
        rows = self._extract_rows(table)
        results = self._extract_results(rows, indices)
        return results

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

    def _extract_results(self, rows: Iterator[Tag], indices: tuple[int, int]) -> list[ScrapeResult]:
        setnr_index, name_index = indices
        table_id = self.Selectors.TABLE_ID
        required_cells = max(setnr_index, name_index) + 1

        results: list[ScrapeResult] = []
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
            result = ScrapeResult(id=id, name=name)
            results.append(result)

        return results


def _parse_args() -> argparse.Namespace:
    sources = sorted(_SOURCES.keys())
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "sources",
        nargs="*",
        choices=[_ALL] + sources,
        metavar="SOURCE",
        help=f"Sources to scrape: {_ALL}, {', '.join(sources)} (default: {_ALL})",
    )
    parser.add_argument("--output-dir", help="Output directory where fetched list of sets is saved")
    return parser.parse_args()


def _selected(names: list[str]) -> list[type[Source]]:
    if _ALL in names:
        return list(_SOURCES.values())
    seen: set[str] = set()
    return [_SOURCES[name] for name in names if not (name in seen or seen.add(name))]


def _save_results(results: list[ScrapeResult], filepath: Path) -> None:
    payload = [asdict(result, dict_factory=lambda x: {k: v for (k, v) in x if v is not None}) for result in results]
    with open(filepath, "w") as file_handle:
        json.dump(payload, file_handle, indent=2, ensure_ascii=True)


def main() -> None:
    args = _parse_args()
    with requests.Session() as session:
        for source in _selected(args.sources):
            try:
                results = source().scrape(session)
                source.logger.info(f"Scraped {len(results)} sets from {source.URL!r}")

                filepath = Path(args.output_dir) / f"{source.NAME.lower()}.json"
                _save_results(results, filepath)
                source.logger.info(f"Saved results to {filepath}")

            except Exception as e:
                source.logger.error(f"Failed to extract sets from {source.URL!r}: {e}")


if __name__ == "__main__":
    main()

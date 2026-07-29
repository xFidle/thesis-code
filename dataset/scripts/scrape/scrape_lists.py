from __future__ import annotations

import argparse
import logging
from abc import ABC, abstractmethod
from enum import StrEnum
from pathlib import Path
from socket import timeout
from typing import Any, ClassVar

import requests
from bs4 import BeautifulSoup, Tag

import scripts.common.logger  # noqa: F401

_SOURCES: dict[str, type[Source]] = {}
_ALL = "ALL"

logger = logging.getLogger(__name__)


class ResourceNotFound(Exception):
    # TODO: fix error
    def __init__(self, parent_tag: Tag, elem: str, url: str) -> None:
        super().__init__(f"Resource {'->'.join(self._path(parent_tag) + [elem])} not found in {url} body")

    def _path(self, tag: Tag) -> list[str]:
        return [t.name for t in reversed(list(tag.parents)) if t.name != "[document]"]


class SourceName(StrEnum):
    LDR = "LDR"
    LDD = "LDD"
    STONE_WARS = "STONE_WARS"


class Source(ABC):
    name: ClassVar[SourceName]
    url: ClassVar[str]

    def __init_subclass__(cls, **kw: dict[str, Any]) -> None:
        super().__init_subclass__(**kw)
        _SOURCES[cls.name] = cls

    @abstractmethod
    def scrape(self, session: requests.Session) -> list[str]: ...


class LDRSource(Source):
    name = SourceName.LDR
    url = "https://www.eurobricks.com/forum/forums/topic/48285-key-topic-official-lego-sets-made-in-ldraw/"

    def scrape(self, session: requests.Session) -> list[str]:
        # TODO:
        print("LDR")
        return []


class LDDSource(Source):
    name = SourceName.LDD
    url = "https://www.eurobricks.com/forum/forums/topic/41226-key-topic-official-lego-sets-made-in-ldd/"

    def scrape(self, session: requests.Session) -> list[str]:
        # TODO:
        print("LDD")
        return []


class STONEWARSSource(Source):
    name = SourceName.STONE_WARS
    url = "https://stonewars.com/star-wars/all-sets/"
    table_id = "table_1"
    column = "Setnr."

    def scrape(self, session: requests.Session) -> list[str]:
        # TODO: examine what could be improved, better error handling
        response = session.get(self.url)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "lxml")

        table = soup.find("table", id=self.table_id)
        if table is None:
            raise ResourceNotFound(soup, self.table_id, self.url)

        headers = [th.get_text(strip=True) for th in table.select("thead th")]
        if self.column not in headers:
            raise ResourceNotFound(soup, self.column, self.url)

        index = headers.index(self.column)

        set_numbers: list[str] = []
        for row in table.select("tbody tr"):
            cells = row.select("td")
            set_number = cells[index].get_text(strip=True)
            set_numbers.append(set_number)
        return set_numbers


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
    parser.add_argument("--output", help="Output directory where fetched list of sets is saved")
    return parser.parse_args()


def _selected(names: list[str]) -> list[type[Source]]:
    if _ALL in names:
        return list(_SOURCES.values())
    seen: set[str] = set()
    return [_SOURCES[name] for name in names if not (name in seen or seen.add(name))]


def main() -> None:
    args = _parse_args()
    with requests.Session() as session:
        for source in _selected(args.sources):
            try:
                set_numbers = source().scrape(session)
                logger.info(f"Scraped {len(set_numbers)} set numbers from {source.url!r}")

                output_dir = Path(args.output)
                output_dir.mkdir(exist_ok=True, parents=True)
                filename = output_dir / source.name.lower()
                with open(filename, "w") as file_handle:
                    file_handle.write("\n".join(set_numbers))
                logger.info(f"Saved results to {filename}")

            except Exception as e:
                logger.error(f"Failed to extract set numbers from {source.url}: {e}")


if __name__ == "__main__":
    main()

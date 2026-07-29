from __future__ import annotations

import argparse
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar

import requests
from bs4 import BeautifulSoup, Tag

import scripts.common.logger  # noqa: F401
from scripts.scrape.exception import ResourceNotFoundError

_SOURCES: dict[str, type[Source]] = {}
_ALL = "ALL"

logger = logging.getLogger(__name__)


class SourceName(StrEnum):
    LDR = "LDR"
    LDD = "LDD"
    STONE_WARS = "STONE_WARS"


class Source(ABC):
    NAME: ClassVar[SourceName]
    URL: ClassVar[str]

    def __init_subclass__(cls, **kw: dict[str, Any]) -> None:
        super().__init_subclass__(**kw)
        _SOURCES[cls.NAME] = cls

    @abstractmethod
    def scrape(self, session: requests.Session) -> list[str]: ...


class LDRSource(Source):
    NAME = SourceName.LDR
    URL = "https://www.eurobricks.com/forum/forums/topic/48285-key-topic-official-lego-sets-made-in-ldraw/"

    def scrape(self, session: requests.Session) -> list[str]:
        # TODO:
        print("LDR")
        return []


class LDDSource(Source):
    NAME = SourceName.LDD
    URL = "https://www.eurobricks.com/forum/forums/topic/41226-key-topic-official-lego-sets-made-in-ldd/"

    def scrape(self, session: requests.Session) -> list[str]:
        # TODO:
        print("LDD")
        return []


class STONEWARSSource(Source):
    NAME = SourceName.STONE_WARS
    URL = "https://stonewars.com/star-wars/all-sets/"

    class CoreIdentifiers:
        TABLE_ID = "table_1"
        COLUMN = "Setnr."

    def scrape(self, session: requests.Session) -> list[str]:
        response = session.get(self.URL)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "lxml")

        table_selector = f"table#{self.CoreIdentifiers.TABLE_ID}"
        table = soup.select_one(table_selector)
        if table is None:
            raise ResourceNotFoundError(soup, table_selector)

        headers = [th.get_text(strip=True) for th in table.select("thead th")]
        column_selector = self.CoreIdentifiers.COLUMN
        if column_selector not in headers:
            raise ResourceNotFoundError(table, column_selector)

        index = headers.index(column_selector)
        set_numbers: list[str] = []
        for row in table.select("tbody tr"):
            cells = row.select("td")
            if index >= len(cells):
                logger.warning(f"Skipping row with {len(cells)} cells, expected at least {index + 1}")
                continue
            set_numbers.append(cells[index].get_text(strip=True))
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
                logger.info(f"Scraped {len(set_numbers)} set numbers from {source.URL!r}")

                output_dir = Path(args.output)
                output_dir.mkdir(exist_ok=True, parents=True)
                filename = output_dir / source.NAME.lower()
                with open(filename, "w") as file_handle:
                    file_handle.write("\n".join(set_numbers))
                logger.info(f"Saved results to {filename}")

            except Exception as e:
                logger.error(f"Failed to extract set numbers from {source.URL!r}: {e}")


if __name__ == "__main__":
    main()

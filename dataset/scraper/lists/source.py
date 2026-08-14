from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import reduce
from typing import Any, ClassVar, Iterator

import requests
from bs4 import BeautifulSoup, Tag

from scraper.models import SetOverview, SetsCatalog, SourceName, convert_results_to_catalog, merge

SOURCES: dict[str, type[Source]] = {}

logger = logging.getLogger(__name__)


class Source(ABC):
    """
    Base for a single scrapeable listing of LEGO sets.
    Subclasses self-register in SOURCES.
    """

    NAME: ClassVar[SourceName]
    URL: ClassVar[str]

    logger: logging.LoggerAdapter[logging.Logger]

    def __init_subclass__(cls, register: bool = True, **kw: dict[str, Any]) -> None:
        super().__init_subclass__(**kw)
        if register:
            SOURCES[cls.NAME] = cls
            cls.logger = logging.LoggerAdapter(logger, {"scope": cls.NAME})

    def scrape(self, session: requests.Session) -> SetsCatalog:
        catalogs = [self._extract(soup) for soup in self._soups(session)]
        return reduce(lambda s1, s2: merge(s1, s2), catalogs, SetsCatalog(0, 0, []))

    def _soups(self, session: requests.Session) -> Iterator[BeautifulSoup]:
        yield self._get_soup(session)

    def _get_soup(self, session: requests.Session, **kw: str) -> BeautifulSoup:
        return BeautifulSoup(self._get_html(session, **kw), "lxml")

    def _get_html(self, session: requests.Session, **kw: str) -> str:
        url = self.URL.format(**kw) if kw else self.URL
        response = session.get(url)
        response.raise_for_status()
        return response.text

    @abstractmethod
    def _extract(self, soup: BeautifulSoup) -> SetsCatalog: ...

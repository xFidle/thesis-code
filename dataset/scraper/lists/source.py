from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any, ClassVar

import requests
from bs4 import BeautifulSoup

from scraper.lists.models import ScrapeResult
from scraper.models import SourceName

_REGISTRY: dict[SourceName, type[Source]] = {}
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
            _REGISTRY[cls.NAME] = cls
            cls.logger = logging.LoggerAdapter(logger, {"scope": cls.NAME})

    def scrape(self, session: requests.Session) -> ScrapeResult:
        results = [self._extract(soup) for soup in self._soups(session)]
        return sum(results, ScrapeResult.default())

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
    def _extract(self, soup: BeautifulSoup) -> ScrapeResult: ...


def get_source_by_name(name: SourceName) -> type[Source]:
    return _REGISTRY[name]

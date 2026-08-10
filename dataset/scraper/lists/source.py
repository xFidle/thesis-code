from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, ClassVar

import requests
from bs4 import BeautifulSoup

from scraper.models import SetOverview, SetsCatalog, SourceName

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

    def _get_soup(self, session: requests.Session) -> BeautifulSoup:
        response = session.get(self.URL)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "lxml")
        return soup

    @abstractmethod
    def scrape(self, session: requests.Session) -> SetsCatalog: ...

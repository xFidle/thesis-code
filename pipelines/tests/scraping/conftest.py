from __future__ import annotations

from pathlib import Path
from typing import Protocol

import pytest
from bs4 import BeautifulSoup, Tag

from scraping.models import SetOverview, SetsCatalog, SourceName, convert_results_to_catalog

HTML_DIR = Path(__file__).parent / "fixtures"
DEFAULT_SOURCE = next(iter(SourceName))
DUMMY_URL = "https://www.dummy.com"


class SoupFactory(Protocol):
    def __call__(self, source: str | Path) -> BeautifulSoup: ...


class TagFactory(Protocol):
    def __call__(self, markup: str) -> Tag: ...


@pytest.fixture
def soup() -> SoupFactory:

    def _make(source: str | Path) -> BeautifulSoup:
        markup = (HTML_DIR / source).read_text(encoding="utf-8") if isinstance(source, Path) else source
        return BeautifulSoup(markup, "lxml")

    return _make


@pytest.fixture
def tag() -> TagFactory:

    def _make(markup: str) -> Tag:
        tag = BeautifulSoup(markup, "html.parser").contents[0]
        assert isinstance(tag, Tag), f"{markup!r} is not a single tag"
        return tag

    return _make


class OverviewFactory(Protocol):
    def __call__(
        self, id: str, source: SourceName = ..., name: str | None = None, url: str | None = None
    ) -> SetOverview: ...


@pytest.fixture
def overview() -> OverviewFactory:

    def _make(
        id: str,
        source: SourceName = DEFAULT_SOURCE,
        name: str | None = None,
        url: str | None = None,
    ) -> SetOverview:
        return SetOverview(id=id, name=name if name is not None else id, source=source, url=url)

    return _make


class CatalogFactory(Protocol):
    def __call__(self, *sets: SetOverview) -> SetsCatalog: ...


@pytest.fixture
def catalog(overview: OverviewFactory) -> CatalogFactory:

    def _make(*sets: SetOverview) -> SetsCatalog:
        return convert_results_to_catalog([s for s in sets])

    return _make

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import pytest
from bs4 import BeautifulSoup, Tag

from scraper.models import SetOverview, SourceName

_DEFAULT_SOURCE = next(iter(SourceName))

_HTML_DIR = Path(__file__).parent / "fixtures"
_PAGE_PARSER = "lxml"
_FRAGMENT_PARSER = "html.parser"


class SoupFactory(Protocol):
    def __call__(self, source: str | Path) -> BeautifulSoup: ...


class TagFactory(Protocol):
    def __call__(self, markup: str) -> Tag: ...


@pytest.fixture
def make_soup() -> SoupFactory:

    def _make(source: str | Path) -> BeautifulSoup:
        markup = (_HTML_DIR / source).read_text(encoding="utf-8") if isinstance(source, Path) else source
        return BeautifulSoup(markup, _PAGE_PARSER)

    return _make


@pytest.fixture
def make_tag() -> TagFactory:

    def _make(markup: str) -> Tag:
        tag = BeautifulSoup(markup, _FRAGMENT_PARSER).contents[0]
        assert isinstance(tag, Tag), f"{markup!r} is not a single tag"
        return tag

    return _make


class OverviewFactory(Protocol):
    def __call__(
        self, id: str, source: SourceName = ..., name: str | None = None, url: str | None = None
    ) -> SetOverview: ...


@pytest.fixture
def make_overview() -> OverviewFactory:

    def _make(
        id: str,
        source: SourceName = _DEFAULT_SOURCE,
        name: str | None = None,
        url: str | None = None,
    ) -> SetOverview:
        return SetOverview(id=id, name=name if name is not None else id, source=source, url=url)

    return _make

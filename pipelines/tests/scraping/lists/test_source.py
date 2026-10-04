from __future__ import annotations

from collections.abc import Iterator
from unittest.mock import Mock, call

import pytest
import requests
from bs4 import BeautifulSoup
from typing_extensions import override

from scraping.lists.models import ScrapeMetadata, ScrapeResult
from scraping.lists.source import Registry, Source, get_source_by_name
from tests.scraping.conftest import DEFAULT_SOURCE, DUMMY_URL, CatalogFactory, OverviewFactory


def _session(*pages: str) -> Mock:
    session = Mock(spec=requests.Session)
    session.get.side_effect = [Mock(text=page) for page in pages]
    return session


# ==============================
# `Source.__init_subclass__`
# ==============================


@pytest.mark.parametrize(
    ("registerd"),
    [
        True,
        False,
    ],
    ids=["registered", "opted-out"],
)
def test_a_subclass_registers_itself_unless_it_opts_out(registerd: bool, registry: Registry) -> None:
    class ChildSource(Source, register=registerd):
        NAME = DEFAULT_SOURCE
        URL = DUMMY_URL

    assert (ChildSource in registry.values()) is registerd
    name = ChildSource.NAME
    if registerd:
        assert get_source_by_name(name) is ChildSource
    else:
        with pytest.raises(KeyError):
            _ = get_source_by_name(name)


# ================
# `Source.scrape`
# ================
def test_scrape_folds_one_result_per_page(overview: OverviewFactory, catalog: CatalogFactory) -> None:
    pages = [
        ScrapeResult(catalog(overview("75192"), overview("10179")), ScrapeMetadata(seen=5, kept=2, skipped=3)),
        ScrapeResult(catalog(overview("75192")), ScrapeMetadata(seen=4, kept=1, skipped=3)),
    ]
    extract = Mock(side_effect=pages)

    class PagedSource(Source, register=False):
        NAME = DEFAULT_SOURCE
        URL = DUMMY_URL

        @override
        def _soups(self, session: requests.Session) -> Iterator[BeautifulSoup]:
            yield from [BeautifulSoup("", "lxml") for _ in pages]

        @override
        def _extract(self, soup: BeautifulSoup) -> ScrapeResult:
            return extract()

    _ = PagedSource().scrape(_session())
    assert extract.call_count == len(pages)


def test_scrape_of_a_single_page_parses_one_soup() -> None:
    extract = Mock(return_value=ScrapeResult.default())

    class SinglePageSource(Source, register=False):
        NAME = DEFAULT_SOURCE
        URL = DUMMY_URL

        @override
        def _extract(self, soup: BeautifulSoup) -> ScrapeResult:
            return extract(soup)

    session = _session("<html><body><p>75192</p></body></html>")
    _ = SinglePageSource().scrape(session)
    assert extract.call_count == 1
    assert extract.call_args.args[0].get_text(strip=True) == "75192"


# ====================
# `Source._get_html`
# ====================
def test_get_html_formats_the_url() -> None:
    extract = Mock(return_value=ScrapeResult.default())
    url = DUMMY_URL + "?page={page}"
    body = "<html>{page}<html>"

    class TestSource(Source, register=False):
        NAME = DEFAULT_SOURCE
        URL = url

        @override
        def _extract(self, soup: BeautifulSoup) -> ScrapeResult:
            return extract(soup)

    n = 5
    source = TestSource()
    session = _session(*[body.format(page=i) for i in range(n)])
    for i in range(n):
        assert source._get_html(session, page=str(i)) == body.format(page=i)
    assert session.get.call_args_list == [call(url.format(page=i)) for i in range(n)]


def test_get_html_raises_for_status() -> None:
    extract = Mock(return_value=ScrapeResult.default())

    class TestSource(Source, register=False):
        NAME = DEFAULT_SOURCE
        URL = DUMMY_URL

        @override
        def _extract(self, soup: BeautifulSoup) -> ScrapeResult:
            return extract(soup)

    session = Mock(spec=requests.Session)
    session.get.return_value = Mock(raise_for_status=Mock(side_effect=requests.HTTPError))
    with pytest.raises(requests.HTTPError):
        _ = TestSource()._get_html(session)

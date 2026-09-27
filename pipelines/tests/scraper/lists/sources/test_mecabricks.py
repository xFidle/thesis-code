from __future__ import annotations

from collections.abc import Callable
from typing import Protocol
from unittest.mock import Mock

import pytest
import requests

from scraper.exceptions import HTMLError, HTMLMalformedError, HTMLNodeNotFound, HTMLTextFormatError
from scraper.lists.models import ScrapeMetadata
from scraper.lists.sources.mecabricks import MecabricksSource
from scraper.models import SourceName
from tests.scraper.conftest import SoupFactory, TagFactory

_SRC = MecabricksSource


# ========
# fixtures
# ========
class GridFactory(Protocol):
    def __call__(self, *cards: str, list_id: str = ...) -> str: ...


class CardFactory(Protocol):
    def __call__(self, set_id: str, name: str, href: str, id_class: str = ..., title_class: str = ...) -> str: ...


class SessionFactory(Protocol):
    def __call__(self, *pages: str, beyond: str) -> Mock: ...


@pytest.fixture
def grid() -> GridFactory:

    def _make(*cards: str, list_id: str = _SRC.Selectors.LIST_ID) -> str:
        return f"<ul id={list_id}>{''.join(cards)}</ul>"

    return _make


@pytest.fixture
def card() -> CardFactory:

    def _make(
        set_id: str,
        name: str,
        href: str,
        id_class: str = _SRC.Selectors.ID_CLASS,
        title_class: str = _SRC.Selectors.TITLE_CLASS,
    ) -> str:
        return (
            "<li>"
            f'<div class="{id_class}">{set_id}</div>'
            f'<div class="{title_class}"><a href="{href}">{name}</a></div>'
            "</li>"
        )

    return _make


@pytest.fixture
def session() -> SessionFactory:

    def _make(*pages: str, beyond: str) -> Mock:
        by_url = {_SRC.URL.format(page=page): html for page, html in enumerate(pages, start=1)}

        def get(url: str) -> Mock:
            return Mock(text=by_url.get(url, beyond))

        session = Mock(spec=requests.Session)
        session.get.side_effect = get
        return session

    return _make


# ==============================
# `MecabricksSource._extract`
# ==============================
def test_extract_builds_a_catalog_from_the_models_grid(soup: SoupFactory, grid: GridFactory, card: CardFactory) -> None:
    markup = grid(
        card("75192", name="Millennium Falcon", href="/en/models/75192-millennium-falcon"),
        card("10179-1", name="Ultimate Collector's Millennium Falcon", href="/en/models/10179-ucs-falcon"),
    )
    result = MecabricksSource()._extract(soup(markup))

    sets = result.catalog.sets
    assert len(sets) == 2

    s1, s2 = sets[0], sets[1]

    assert s1.id == "75192"
    assert s1.name == "Millennium Falcon"
    assert s1.source == SourceName.MECABRICKS

    assert s2.id == "10179"
    assert s2.name == "Ultimate Collector's Millennium Falcon"
    assert s2.source == SourceName.MECABRICKS

    assert result.metadata == ScrapeMetadata(seen=2, kept=2, skipped=0)


def test_model_urls_are_rewritten_to_workshop_urls(soup: SoupFactory, grid: GridFactory, card: CardFactory) -> None:
    markup = grid(
        card("75192", name="Millennium Falcon", href="/en/models/75192-millennium-falcon"),
    )
    result = MecabricksSource()._extract(soup(markup))

    assert result.catalog.sets[0].url == "/en/workshop/75192-millennium-falcon"


def test_a_missing_grid_raises(soup: SoupFactory, grid: GridFactory, card: CardFactory) -> None:
    markup = grid(list_id="grid_67")

    with pytest.raises(HTMLNodeNotFound):
        _ = MecabricksSource()._extract(soup(markup))


_MALFORMED_CARDS: list[Callable[[CardFactory], str]] = [
    lambda card: card("Custom set", name="Custom set", href="/en/models/custom-set"),
    lambda _: '<li><div class="title"><a href="/en/models/x">Falcon</a></div></li>',
    lambda _: '<li><div class="reference">75192</div></li>',
    lambda _: '<li><div class="reference">75192</div><div class="title">Falcon</div></li>',
    lambda _: (
        '<li><div class="reference">75192</div><div class="reference">10179</div>'
        '<div class="title"><a href="/en/models/x">Falcon</a></div></li>'
    ),
]


@pytest.mark.parametrize(
    ("make_card"),
    _MALFORMED_CARDS,
    ids=["unparsable-reference", "no-reference", "no-title", "title-without-anchor", "two-references"],
)
def test_malformed_card_is_skipped(
    make_card: Callable[[CardFactory], str], soup: SoupFactory, grid: GridFactory, card: CardFactory
) -> None:
    markup = grid(make_card(card))
    result = MecabricksSource()._extract(soup(markup))

    assert len(result.catalog.sets) == 0
    assert result.metadata == ScrapeMetadata(seen=1, kept=0, skipped=1)


# ============================
# `MecabricksSource._soups`
# ============================
def test_soups_stops_at_the_first_empty_grid(grid: GridFactory, card: CardFactory, session: SessionFactory) -> None:
    pages = [
        grid(card("75192", name="Millennium Falcon", href="/en/models/75192-millennium-falcon")),
        grid(card("10179-1", name="Ultimate Collector's Millennium Falcon", href="/en/models/10179-ucs-falcon")),
    ]
    mock_session = session(*pages, beyond=grid())

    soups = list(MecabricksSource()._soups(mock_session))

    assert len(soups) == len(pages)


def test_soups_pages_past_the_first_batch(grid: GridFactory, card: CardFactory, session: SessionFactory) -> None:
    n = _SRC.Config.MAX_CONCURRENCY + 2
    pages = [grid(card("75192", name="Millennium Falcon", href="/en/models/75192-millennium-falcon")) for _ in range(n)]
    mock_session = session(*pages, beyond=grid())

    soups = list(MecabricksSource()._soups(mock_session))

    assert len(soups) == n


def test_soups_raises_when_a_page_has_no_grid(session: SessionFactory) -> None:
    mock_session = session(beyond="<html><body></body></html>")
    with pytest.raises(HTMLNodeNotFound):
        _ = list(MecabricksSource()._soups(mock_session))


# =========================================
# `MecabricksSource._select_exactly_one`
# =========================================


@pytest.mark.parametrize(
    ("markup", "expected"),
    [
        ("<div></div>", HTMLNodeNotFound),
        ('<div><span class="reference">75192</span><span class="reference">10179</span></div>', HTMLMalformedError),
    ],
    ids=["none", "two"],
)
def test_select_exactly_one_rejects_any_other_count(markup: str, expected: type[HTMLError], tag: TagFactory) -> None:
    with pytest.raises(expected):
        _ = MecabricksSource()._select_exactly_one(tag(markup), "span.reference")


# ====================================
# `MecabricksSource._resolve_set_id`
# ====================================
@pytest.mark.parametrize(
    ("text", "id"),
    [
        ("75192", "75192"),
        ("10179-1", "10179"),
        ("10179 - 1", "10179"),
    ],
    ids=["plain", "dashed-variant", "spaced-variant"],
)
def test_reference_parses_into_a_set_id(text: str, id: str) -> None:
    assert MecabricksSource()._resolve_set_id(text) == id


@pytest.mark.parametrize(
    ("text"),
    [
        "",
        "Coming soon",
        "75192-",
        "75192-1-2",
        "#75192",
    ],
    ids=["empty", "text", "trailing-dash", "two-variants", "hash-prefixed"],
)
def test_reference_rejects_other_formats(text: str) -> None:
    with pytest.raises(HTMLTextFormatError):
        _ = MecabricksSource()._resolve_set_id(text)

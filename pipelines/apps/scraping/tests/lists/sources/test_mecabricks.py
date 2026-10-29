from __future__ import annotations

from unittest.mock import Mock

import pytest
import requests

from scraping.exceptions import HTMLError, HTMLMalformedError, HTMLNodeNotFound, HTMLTextFormatError
from scraping.lists.models import ScrapeMetadata
from scraping.lists.sources.mecabricks import MecabricksSource
from scraping.models import SourceName
from tests._helpers import soup, tag


# =======
# helpers
# =======
def grid(*cards: str, list_id: str = MecabricksSource.Selectors.LIST_ID) -> str:
    return f"<ul id={list_id}>{''.join(cards)}</ul>"


def reference(set_id: str) -> str:
    return f'<div class="{MecabricksSource.Selectors.ID_CLASS}">{set_id}</div>'


def title(name: str, href: str | None = None) -> str:
    text = name if href is None else f'<a href="{href}">{name}</a>'
    return f'<div class="{MecabricksSource.Selectors.TITLE_CLASS}">{text}</div>'


def card(set_id: str, name: str, href: str) -> str:
    return f"<li>{reference(set_id)}{title(name, href)}</li>"


def session(*pages: str, beyond: str) -> Mock:
    by_url = {MecabricksSource.URL.format(page=page): html for page, html in enumerate(pages, start=1)}

    def get(url: str) -> Mock:
        return Mock(text=by_url.get(url, beyond))

    session = Mock(spec=requests.Session)
    session.get.side_effect = get
    return session


# ==============================
# `MecabricksSource._extract`
# ==============================
def test_extract_builds_a_catalog_from_the_models_grid() -> None:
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


def test_model_urls_are_rewritten_to_workshop_urls() -> None:
    markup = grid(
        card("75192", name="Millennium Falcon", href="/en/models/75192-millennium-falcon"),
    )
    result = MecabricksSource()._extract(soup(markup))
    assert result.catalog.sets[0].url == "/en/workshop/75192-millennium-falcon"


def test_a_missing_grid_raises() -> None:
    markup = grid(list_id="grid_67")
    with pytest.raises(HTMLNodeNotFound):
        _ = MecabricksSource()._extract(soup(markup))


@pytest.mark.parametrize(
    ("malformed_card"),
    [
        card("Custom set", name="Custom set", href="/en/models/custom-set"),
        f"<li>{title('Falcon', href='/en/models/x')}</li>",
        f"<li>{reference('75192')}</li>",
        f"<li>{reference('75192')}{title('Falcon')}</li>",
        f"<li>{reference('75192')}{reference('10179')}{title('Falcon', href='/en/models/x')}</li>",
    ],
    ids=["unparsable_reference", "no_reference", "no_title", "title_without_anchor", "two_references"],
)
def test_malformed_card_is_skipped(malformed_card: str) -> None:
    markup = grid(malformed_card)
    result = MecabricksSource()._extract(soup(markup))
    assert len(result.catalog.sets) == 0
    assert result.metadata == ScrapeMetadata(seen=1, kept=0, skipped=1)


# ============================
# `MecabricksSource._soups`
# ============================
def test_soups_stops_at_the_first_empty_grid() -> None:
    pages = [
        grid(card("75192", name="Millennium Falcon", href="/en/models/75192-millennium-falcon")),
        grid(card("10179-1", name="Ultimate Collector's Millennium Falcon", href="/en/models/10179-ucs-falcon")),
    ]
    mock_session = session(*pages, beyond=grid())
    soups = list(MecabricksSource()._soups(mock_session))
    assert len(soups) == len(pages)


def test_soups_pages_past_the_first_batch() -> None:
    n = MecabricksSource.Config.MAX_CONCURRENCY + 2
    pages = [grid(card("75192", name="Millennium Falcon", href="/en/models/75192-millennium-falcon")) for _ in range(n)]
    mock_session = session(*pages, beyond=grid())
    soups = list(MecabricksSource()._soups(mock_session))
    assert len(soups) == n


def test_soups_raises_when_a_page_has_no_grid() -> None:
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
def test_select_exactly_one_rejects_any_other_count(markup: str, expected: type[HTMLError]) -> None:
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
    ids=["plain", "dashed_variant", "spaced_variant"],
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
    ids=["empty", "text", "trailing_dash", "two_variants", "hash_prefixed"],
)
def test_reference_rejects_other_formats(text: str) -> None:
    with pytest.raises(HTMLTextFormatError):
        _ = MecabricksSource()._resolve_set_id(text)

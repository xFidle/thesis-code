from __future__ import annotations

from typing import Protocol
from unittest.mock import Mock

import pytest
import requests

from scraper.exceptions import HTMLNodeNotFound, HTMLTextFormatError
from scraper.lists.models import ScrapeMetadata
from scraper.lists.sources.eurobricks import EurobricksBlueprint, EurobricksLDDSource, EurobricksLDRSource
from scraper.models import SourceName
from tests.scraper.conftest import SoupFactory

_HEADER = EurobricksLDRSource.Selectors.HEADER_PATTERN
_COMMENT_ID = EurobricksLDDSource.Selectors.COMMENT_IDS[0]


# ========
# fixtures
# ========
class CommentFactory(Protocol):
    def __call__(self, *paragraphs: str, comment_id: str = ...) -> str: ...


class ParagraphFactory(Protocol):
    def __call__(self, *entries: str, header: str = ...) -> str: ...


class EntryFactory(Protocol):
    def __call__(self, set_id: str, name: str, href: str, author: str = ...) -> str: ...


class PageFactory(Protocol):
    def __call__(self, *paragraphs: str, source_cls: type[EurobricksBlueprint] = ...) -> str: ...


class SessionFactory(Protocol):
    def __call__(self, text: str) -> Mock: ...


@pytest.fixture
def comment() -> CommentFactory:

    def _make(*paragraphs: str, comment_id: str = _COMMENT_ID) -> str:
        return f"<div id={comment_id}>{''.join(paragraphs)}</div>"

    return _make


@pytest.fixture
def paragraph() -> ParagraphFactory:

    def _make(*entries: str, header: str = _HEADER) -> str:
        return f"<p><strong>{header}</strong><br>{''.join(entries)}</p>"

    return _make


@pytest.fixture
def entry() -> EntryFactory:

    def _make(set_id: str, name: str, href: str, author: str = "Author") -> str:
        return f'<a href="{href}">{set_id}</a> - {name} - by <strong>{author}</strong><br>'

    return _make


@pytest.fixture
def page(comment: CommentFactory) -> PageFactory:

    def _make(*paragraphs: str, source_cls: type[EurobricksBlueprint] = EurobricksLDRSource) -> str:
        first, *rest = source_cls.Selectors.COMMENT_IDS
        comments = [comment(*paragraphs, comment_id=first)] + [comment(comment_id=id) for id in rest]
        return f"<html><body>{''.join(comments)}</body></html>"

    return _make


@pytest.fixture
def session() -> SessionFactory:

    def _make(text: str) -> Mock:
        session = Mock(spec=requests.Session)
        session.get.return_value = Mock(text=text)
        return session

    return _make


# ===================================
# `EurobricksBlueprint._extract`
# ===================================
def test_extract_builds_a_catalog_from_a_star_wars_paragraph(
    soup: SoupFactory, page: PageFactory, paragraph: ParagraphFactory, entry: EntryFactory
) -> None:
    markup = page(
        paragraph(
            _HEADER,
            entry("75192", "Millennium Falcon", href="/files/75192.mpd"),
            entry("10179-1", "Ultimate Collector's Millennium Falcon", href="/files/10179.mpd"),
        )
    )
    result = EurobricksLDRSource()._extract(soup(markup))

    sets = result.catalog.sets
    assert len(sets) == 2

    s1, s2 = sets[0], sets[1]

    assert s1.id == "75192"
    assert s1.name == "Millennium Falcon"
    assert s1.url == "/files/75192.mpd"
    assert s1.source == SourceName.EUROBRICKS_LDR

    assert s2.id == "10179-1"
    assert s2.name == "Ultimate Collector's Millennium Falcon"
    assert s2.url == "/files/10179.mpd"
    assert s2.source == SourceName.EUROBRICKS_LDR

    assert result.metadata == ScrapeMetadata(seen=2, kept=2, skipped=0)


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("Star Wars", 1),
        ("LEGO Star Wars (2015)", 1),
        ("Technic", 0),
    ],
    ids=["exact", "embedded", "other-theme"],
)
def test_headers_are_matched_as_a_substring(
    header: str,
    expected: int,
    soup: SoupFactory,
    page: PageFactory,
    paragraph: ParagraphFactory,
    entry: EntryFactory,
) -> None:
    markup = page(paragraph(entry("75192", "Millennium Falcon", href="/files/75192.mpd"), header=header))
    result = EurobricksLDRSource()._extract(soup(markup))

    assert len(result.catalog.sets) == expected


def test_a_paragraph_without_a_matching_header_is_not_counted(
    soup: SoupFactory, page: PageFactory, paragraph: ParagraphFactory, entry: EntryFactory
) -> None:
    markup = page(
        paragraph(entry("75192", "Millennium Falcon", href="/files/75192.mpd"), header=_HEADER),
        paragraph(entry("42100", "Liebherr R 9800", href="/files/42100.mpd"), header="Technic"),
    )
    result = EurobricksLDRSource()._extract(soup(markup))

    assert [s.id for s in result.catalog.sets] == ["75192"]
    assert result.metadata == ScrapeMetadata(seen=1, kept=1, skipped=0)


def test_a_paragraph_not_starting_with_a_header_is_ignored(
    soup: SoupFactory, page: PageFactory, entry: EntryFactory
) -> None:
    markup = page(f"<p>{_HEADER}<br>{entry('75192', 'Millennium Falcon', href='/files/75192.mpd')}</p>")
    result = EurobricksLDRSource()._extract(soup(markup))

    assert len(result.catalog.sets) == 0
    assert result.metadata == ScrapeMetadata(seen=0, kept=0, skipped=0)


@pytest.mark.parametrize(
    ("invalid_entry"),
    [
        ('<a href="/profile/author">Author</a> also builds sets<br>'),
        ('<a href="/files/10179.mpd">10179</a> - Ultimate Collector\'s Millennium Falcon<br>'),
        ('<a href="/files/75192.mpd">75192</a>'),
    ],
    ids=["non-set-anchor", "no-by-suffix", "no-following-text"],
)
def test_invalid_entry_is_skipped(
    invalid_entry: str,
    soup: SoupFactory,
    page: PageFactory,
    paragraph: ParagraphFactory,
    entry: EntryFactory,
) -> None:
    markup = page(paragraph(entry("75192", "Millennium Falcon", href="/files/75192.mpd"), invalid_entry))

    result = EurobricksLDRSource()._extract(soup(markup))

    assert [s.id for s in result.catalog.sets] == ["75192"]
    assert result.metadata == ScrapeMetadata(seen=2, kept=1, skipped=1)


def test_a_missing_comment_raises(
    soup: SoupFactory, comment: CommentFactory, paragraph: ParagraphFactory, entry: EntryFactory
) -> None:
    only_first = comment(
        paragraph(entry("75192", "Millennium Falcon", href="/files/75192.mpd")), comment_id=_COMMENT_ID
    )

    with pytest.raises(HTMLNodeNotFound):
        _ = EurobricksLDRSource()._extract(soup(f"<html><body>{only_first}</body></html>"))


def test_every_configured_comment_is_scanned(
    soup: SoupFactory, comment: CommentFactory, paragraph: ParagraphFactory, entry: EntryFactory
) -> None:
    ids = EurobricksLDRSource.Selectors.COMMENT_IDS
    comments = [
        comment(paragraph(entry(str(i), f"Set {i}", href=f"/files/{i}.mpd")), comment_id=id)
        for i, id in enumerate(ids, start=1)
    ]
    result = EurobricksLDRSource()._extract(soup(f"<html><body>{''.join(comments)}</body></html>"))

    assert [s.id for s in result.catalog.sets] == [str(i) for i in range(1, len(ids) + 1)]


def test_a_paragraph_whose_header_follows_a_leading_br_is_scraped(
    soup: SoupFactory, page: PageFactory, entry: EntryFactory
) -> None:
    markup = page(f"<p><br><strong>{_HEADER}</strong><br>{entry('75192', 'Millennium Falcon', href='/f.mpd')}</p>")
    result = EurobricksLDRSource()._extract(soup(markup))

    assert [s.id for s in result.catalog.sets] == ["75192"]
    assert result.metadata == ScrapeMetadata(seen=1, kept=1, skipped=0)


@pytest.mark.parametrize(("source_cls"), [EurobricksLDRSource, EurobricksLDDSource], ids=["ldr", "ldd"])
def test_both_sources_extract_alike_and_tag_their_own_name(
    source_cls: type[EurobricksBlueprint],
    soup: SoupFactory,
    page: PageFactory,
    paragraph: ParagraphFactory,
    entry: EntryFactory,
) -> None:
    markup = page(
        paragraph(entry("75192", "Millennium Falcon", href="/files/75192.mpd")),
        source_cls=source_cls,
    )
    result = source_cls()._extract(soup(markup))

    set_overview = result.catalog.sets[0]
    assert set_overview.id == "75192"
    assert set_overview.name == "Millennium Falcon"
    assert set_overview.source == source_cls.NAME


# =======================================
# `EurobricksBlueprint._resolve_set_id`
# =======================================
@pytest.mark.parametrize(("text"), ["75192", "10179-1"], ids=["plain", "dashed-variant"])
def test_anchor_text_parses_into_a_set_id(text: str) -> None:
    assert EurobricksLDRSource()._resolve_set_id(text) == text


@pytest.mark.parametrize(
    ("text"),
    ["", "Author", "75192-", "#75192", "75192-1-2"],
    ids=["empty", "text", "trailing-dash", "hash-prefixed", "two-variants"],
)
def test_anchor_text_rejects_other_formats(text: str) -> None:
    with pytest.raises(HTMLTextFormatError):
        _ = EurobricksLDRSource()._resolve_set_id(text)


# =========================================
# `EurobricksBlueprint._resolve_set_name`
# =========================================
@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("- Millennium Falcon - by", "Millennium Falcon"),
        ("-Millennium Falcon-by", "Millennium Falcon"),
        ("- Falcon - UCS - by", "Falcon - UCS"),
    ],
    ids=["spaced", "tight", "dashed-name"],
)
def test_sibling_text_parses_into_a_set_name(text: str, name: str) -> None:
    assert EurobricksLDRSource()._resolve_set_name(text) == name


@pytest.mark.parametrize(
    ("text"),
    [
        "",
        "Millennium Falcon",
        "- Millennium Falcon",
        "- Millennium Falcon - by Author",
    ],
    ids=["empty", "no-dashes", "no-by", "trailing-author"],
)
def test_sibling_text_rejects_other_formats(text: str) -> None:
    with pytest.raises(HTMLTextFormatError):
        _ = EurobricksLDRSource()._resolve_set_name(text)


# =====================================
# `EurobricksLDRSource._get_soup`
# =====================================
def test_newline_tokens_become_paragraph_and_line_breaks(session: SessionFactory) -> None:
    text = "\n".join(
        [
            "<html><body>",
            f"<p><strong>{_HEADER}</strong>[newline]75192 - Millennium Falcon - by",
            "[newline]10179 - Ultimate Collector's Millennium Falcon - by",
            "</p></body></html>",
        ]
    )
    soup = EurobricksLDRSource()._get_soup(session(text))

    assert len(soup.select("p")) == 2
    assert len(soup.select("br")) == 1

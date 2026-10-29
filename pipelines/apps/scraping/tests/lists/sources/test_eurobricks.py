from __future__ import annotations

from unittest.mock import Mock

import pytest
import requests

from scraping.exceptions import HTMLNodeNotFound, HTMLTextFormatError
from scraping.lists.models import ScrapeMetadata
from scraping.lists.sources.eurobricks import EurobricksBlueprint, EurobricksLDDSource, EurobricksLDRSource
from scraping.models import SourceName
from tests._helpers import soup


# =======
# helpers
# =======
def comment(*paragraphs: str, comment_id: str = EurobricksLDDSource.Selectors.COMMENT_IDS[0]) -> str:
    return f"<div id={comment_id}>{''.join(paragraphs)}</div>"


def paragraph(*entries: str, header: str = EurobricksLDRSource.Selectors.HEADER_PATTERN) -> str:
    return f"<p><strong>{header}</strong><br>{''.join(entries)}</p>"


def entry(set_id: str, name: str, href: str, author: str = "Author") -> str:
    return f'<a href="{href}">{set_id}</a> - {name} - by <strong>{author}</strong><br>'


def page(*paragraphs: str, source_cls: type[EurobricksBlueprint] = EurobricksLDRSource) -> str:
    first, *rest = source_cls.Selectors.COMMENT_IDS
    comments = [comment(*paragraphs, comment_id=first)] + [comment(comment_id=id) for id in rest]
    return f"<html><body>{''.join(comments)}</body></html>"


def session(text: str) -> Mock:
    session = Mock(spec=requests.Session)
    session.get.return_value = Mock(text=text)
    return session


# ===================================
# `EurobricksBlueprint._extract`
# ===================================
def test_extract_builds_a_catalog_from_a_star_wars_paragraph() -> None:
    markup = page(
        paragraph(
            EurobricksLDRSource.Selectors.HEADER_PATTERN,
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
    ids=["exact", "embedded", "other_theme"],
)
def test_headers_are_matched_as_a_substring(header: str, expected: int) -> None:
    markup = page(paragraph(entry("75192", "Millennium Falcon", href="/files/75192.mpd"), header=header))
    result = EurobricksLDRSource()._extract(soup(markup))
    assert len(result.catalog.sets) == expected


def test_a_paragraph_without_a_matching_header_is_not_counted() -> None:
    markup = page(
        paragraph(
            entry("75192", "Millennium Falcon", href="/files/75192.mpd"),
            header=EurobricksLDRSource.Selectors.HEADER_PATTERN,
        ),
        paragraph(entry("42100", "Liebherr R 9800", href="/files/42100.mpd"), header="Technic"),
    )
    result = EurobricksLDRSource()._extract(soup(markup))
    assert [s.id for s in result.catalog.sets] == ["75192"]
    assert result.metadata == ScrapeMetadata(seen=1, kept=1, skipped=0)


def test_a_paragraph_not_starting_with_a_header_is_ignored() -> None:
    markup = page(
        f"<p>{EurobricksLDRSource.Selectors.HEADER_PATTERN}<br>{entry('75192', 'Millennium Falcon', href='/files/75192.mpd')}</p>"
    )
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
    ids=["non_set_anchor", "no_by_suffix", "no_following_text"],
)
def test_invalid_entry_is_skipped(invalid_entry: str) -> None:
    markup = page(paragraph(entry("75192", "Millennium Falcon", href="/files/75192.mpd"), invalid_entry))
    result = EurobricksLDRSource()._extract(soup(markup))
    assert [s.id for s in result.catalog.sets] == ["75192"]
    assert result.metadata == ScrapeMetadata(seen=2, kept=1, skipped=1)


def test_a_missing_comment_raises() -> None:
    only_first = comment(
        paragraph(entry("75192", "Millennium Falcon", href="/files/75192.mpd")),
        comment_id=EurobricksLDDSource.Selectors.COMMENT_IDS[0],
    )
    with pytest.raises(HTMLNodeNotFound):
        _ = EurobricksLDRSource()._extract(soup(f"<html><body>{only_first}</body></html>"))


def test_every_configured_comment_is_scanned() -> None:
    ids = EurobricksLDRSource.Selectors.COMMENT_IDS
    comments = [
        comment(paragraph(entry(str(i), f"Set {i}", href=f"/files/{i}.mpd")), comment_id=id)
        for i, id in enumerate(ids, start=1)
    ]
    result = EurobricksLDRSource()._extract(soup(f"<html><body>{''.join(comments)}</body></html>"))
    assert [s.id for s in result.catalog.sets] == [str(i) for i in range(1, len(ids) + 1)]


def test_a_paragraph_whose_header_follows_a_leading_br_is_scraped() -> None:
    markup = page(
        f"<p><br><strong>{EurobricksLDRSource.Selectors.HEADER_PATTERN}</strong><br>{entry('75192', 'Millennium Falcon', href='/f.mpd')}</p>"
    )
    result = EurobricksLDRSource()._extract(soup(markup))
    assert [s.id for s in result.catalog.sets] == ["75192"]
    assert result.metadata == ScrapeMetadata(seen=1, kept=1, skipped=0)


@pytest.mark.parametrize(("source_cls"), [EurobricksLDRSource, EurobricksLDDSource], ids=["ldr", "ldd"])
def test_both_sources_extract_alike_and_tag_their_own_name(source_cls: type[EurobricksBlueprint]) -> None:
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
@pytest.mark.parametrize(("text"), ["75192", "10179-1"], ids=["plain", "dashed_variant"])
def test_anchor_text_parses_into_a_set_id(text: str) -> None:
    assert EurobricksLDRSource()._resolve_set_id(text) == text


@pytest.mark.parametrize(
    ("text"),
    ["", "Author", "75192-", "#75192", "75192-1-2"],
    ids=["empty", "text", "trailing_dash", "hash_prefixed", "two_variants"],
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
    ids=["spaced", "tight", "dashed_name"],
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
    ids=["empty", "no_dashes", "no_by", "trailing_author"],
)
def test_sibling_text_rejects_other_formats(text: str) -> None:
    with pytest.raises(HTMLTextFormatError):
        _ = EurobricksLDRSource()._resolve_set_name(text)


# =====================================
# `EurobricksLDRSource._get_soup`
# =====================================
def test_newline_tokens_become_paragraph_and_line_breaks() -> None:
    text = "\n".join(
        [
            "<html><body>",
            f"<p><strong>{EurobricksLDRSource.Selectors.HEADER_PATTERN}</strong>[newline]75192 - Millennium Falcon - by",
            "[newline]10179 - Ultimate Collector's Millennium Falcon - by",
            "</p></body></html>",
        ]
    )
    soup = EurobricksLDRSource()._get_soup(session(text))
    assert len(soup.select("p")) == 2
    assert len(soup.select("br")) == 1

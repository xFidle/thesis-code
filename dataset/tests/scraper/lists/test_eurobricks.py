from __future__ import annotations

import pytest

from scraper.exceptions import HTMLTextFormatError
from scraper.lists.eurobricks import EurobricksLDRSource


@pytest.fixture
def source() -> EurobricksLDRSource:
    return EurobricksLDRSource()


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("75192"),
        pytest.param("10179-1"),
    ],
)
def test_find_set_id(source: EurobricksLDRSource, text: str) -> None:
    assert source._resolve_set_id(text) == text


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(""),
        pytest.param("here"),
        pytest.param("75192a"),
        pytest.param("75192-"),
        pytest.param("75192 10179"),
    ],
)
def test_find_set_id_rejects(source: EurobricksLDRSource, text: str) -> None:
    with pytest.raises(HTMLTextFormatError):
        source._resolve_set_id(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("- Millennium Falcon - by", "Millennium Falcon"),
        pytest.param("-Millennium Falcon-by", "Millennium Falcon"),
        pytest.param("- Millennium Falcon - by ", "Millennium Falcon"),
        pytest.param("- Death Star - Final Duel - by", "Death Star - Final Duel"),
    ],
)
def test_find_set_name(source: EurobricksLDRSource, text: str, expected: str) -> None:
    assert source._resolve_set_name(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(""),
        pytest.param("Millennium Falcon - by"),
        pytest.param("- Millennium Falcon"),
        pytest.param("Millennium Falcon"),
    ],
)
def test_find_set_name_rejects(source: EurobricksLDRSource, text: str) -> None:
    with pytest.raises(HTMLTextFormatError):
        source._resolve_set_name(text)

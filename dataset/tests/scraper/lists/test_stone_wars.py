from __future__ import annotations

from datetime import date

import pytest

from scraper.exceptions import HTMLTextFormatError
from scraper.lists.stone_wars import StoneWarsSource


@pytest.fixture
def source() -> StoneWarsSource:
    return StoneWarsSource()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("2017, 09", date(2017, 9, 1)),
        pytest.param("2017, 9", date(2017, 9, 1)),
        pytest.param("1999, 12", date(1999, 12, 1)),
        pytest.param("2024, 01", date(2024, 1, 1)),
    ],
)
def test_find_release_date(source: StoneWarsSource, text: str, expected: date) -> None:
    assert source._resolve_release_date(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(""),
        pytest.param("2017"),
        pytest.param("September 2017"),
        pytest.param("2017,09"),
        pytest.param("2017, 13"),
        pytest.param("2017, 09, 01"),
    ],
)
def test_find_release_date_rejects(source: StoneWarsSource, text: str) -> None:
    with pytest.raises(HTMLTextFormatError):
        source._resolve_release_date(text)


def test_find_release_date_hides_the_underlying_value_error(source: StoneWarsSource) -> None:
    # Raised 'from None' so the skip loop only ever sees an HTMLError.
    with pytest.raises(HTMLTextFormatError) as excinfo:
        source._resolve_release_date("nope")

    assert excinfo.value.__cause__ is None

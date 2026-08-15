from __future__ import annotations

import pytest

from scraper.exceptions import HTMLTextFormatError
from scraper.lists.seymouria import SeymouriaLDRSource


@pytest.fixture
def source() -> SeymouriaLDRSource:
    return SeymouriaLDRSource()


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        pytest.param("75192 Millennium_Falcon.ldr", ("75192", "Millennium Falcon")),
        pytest.param("10179-1_UCS_Falcon.lxf", ("10179-1", "UCS Falcon")),
        pytest.param("75192   Millennium Falcon.ldr", ("75192", "Millennium Falcon")),
        pytest.param("75192___Millennium_Falcon.ldr", ("75192", "Millennium Falcon")),
        pytest.param("7965 Falcon v2.0.ldr", ("7965", "Falcon v2.0")),
        pytest.param("7965 Falcon.LDR", ("7965", "Falcon")),
    ],
)
def test_find_set_id_and_name(source: SeymouriaLDRSource, filename: str, expected: tuple[str, str]) -> None:
    assert source._resolve_set_id_and_name(filename) == expected


@pytest.mark.parametrize(
    "filename",
    [
        pytest.param(""),
        pytest.param("75192 Millennium Falcon"),
        pytest.param("Millennium Falcon.ldr"),
        pytest.param("75192.ldr"),
        pytest.param("75192 .ldr"),
    ],
)
def test_find_set_id_and_name_rejects(source: SeymouriaLDRSource, filename: str) -> None:
    with pytest.raises(HTMLTextFormatError):
        source._resolve_set_id_and_name(filename)

from __future__ import annotations

import pytest

from scraper.exceptions import HTMLAssumption, HTMLError, HTMLMalformedError, HTMLTextFormatError, assumption_to_str


@pytest.mark.parametrize(
    ("assumption", "expected"),
    [
        pytest.param(HTMLAssumption.NODES_EXISTANCE, "nodes existance"),
        pytest.param(HTMLAssumption.NODES_RELATIONS, "nodes relations"),
        pytest.param(HTMLAssumption.TEXT_FORMAT, "text format"),
    ],
)
def test_assumption_to_str(assumption: HTMLAssumption, expected: str) -> None:
    assert assumption_to_str(assumption) == expected


@pytest.mark.parametrize("assumption", list(HTMLAssumption))
def test_error_message_names_the_assumption_and_the_cause(assumption: HTMLAssumption) -> None:
    error = HTMLError("something broke", assumption)
    assert str(error) == f"Assumptions about HTML {assumption_to_str(assumption)} were not met: something broke"


@pytest.mark.parametrize(
    ("error", "assumption"),
    [
        pytest.param(HTMLMalformedError("row is too short"), HTMLAssumption.NODES_RELATIONS),
        pytest.param(HTMLTextFormatError("'x' is not a set number"), HTMLAssumption.TEXT_FORMAT),
    ],
)
def test_subclass_reports_its_own_assumption(error: HTMLError, assumption: HTMLAssumption) -> None:
    assert assumption_to_str(assumption) in str(error)


@pytest.mark.parametrize(
    ("error", "msg"),
    [
        pytest.param(HTMLMalformedError("row is too short"), "row is too short"),
        pytest.param(HTMLTextFormatError("'x' is not a set number"), "'x' is not a set number"),
    ],
)
def test_subclass_carries_its_message(error: HTMLError, msg: str) -> None:
    assert str(error).endswith(msg)

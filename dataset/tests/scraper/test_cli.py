from __future__ import annotations

import argparse
import logging

import pytest

from scraper.cli_utils import ALL, LOG_LEVELS, add_log_level_argument, selected

_CHOICES = {"FIRST": 1, "SECOND": 2, "THIRD": 3}


def test_all_selects_every_choice() -> None:
    assert selected([ALL], _CHOICES) == [1, 2, 3]


def test_all_ignores_the_remaining_names(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert selected([ALL, "SECOND"], _CHOICES) == [1, 2, 3]
    assert [record.levelno for record in caplog.records] == [logging.WARNING]


def test_all_on_its_own_does_not_warn(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        selected([ALL], _CHOICES)
    assert caplog.records == []


def test_selects_the_requested_names_in_the_given_order() -> None:
    assert selected(["THIRD", "FIRST"], _CHOICES) == [3, 1]


def test_deduplicates_preserving_first_seen_order() -> None:
    assert selected(["THIRD", "FIRST", "THIRD"], _CHOICES) == [3, 1]


def test_selecting_nothing_yields_nothing() -> None:
    assert selected([], _CHOICES) == []


def test_unknown_name_raises() -> None:
    with pytest.raises(KeyError):
        selected(["FOURTH"], _CHOICES)

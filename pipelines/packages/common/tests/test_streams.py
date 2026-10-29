from __future__ import annotations

import logging
import os
import subprocess
from typing import Literal

import pytest

from common.streams import capture_messages_from_stream, silence

_LOGGER_NAME = "tests.common.streams"


@pytest.fixture
def logger(caplog: pytest.LogCaptureFixture) -> logging.Logger:
    caplog.set_level(logging.DEBUG, logger=_LOGGER_NAME)
    return logging.getLogger(_LOGGER_NAME)


def _records(caplog: pytest.LogCaptureFixture) -> list[tuple[str, str]]:
    return [(r.levelname, r.getMessage()) for r in caplog.records if r.name == _LOGGER_NAME]


# Writes go straight to the descriptor, as C code  would, bypassing 'sys.stdout'
def _write(fd: int, text: str) -> None:
    _ = os.write(fd, text.encode())


# ==========
# `silence`
# ==========
@pytest.mark.parametrize(("fd"), [1, 2], ids=["stdout", "stderr"])
def test_silence_discards_what_is_written_to_the_descriptor(
    fd: Literal[1, 2], capfd: pytest.CaptureFixture[str]
) -> None:
    with silence(fd):
        _write(fd, "hidden")
    _write(fd, "shown")
    out, err = capfd.readouterr()
    assert (out if fd == 1 else err) == "shown"


def test_silence_discards_output_of_child_processes(capfd: pytest.CaptureFixture[str]) -> None:
    with silence():
        _ = subprocess.run(["echo", "hidden"], check=True)
    assert capfd.readouterr().out == ""


def test_silence_restores_the_descriptor_even_when_the_block_raises(capfd: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(RuntimeError), silence():
        raise RuntimeError("code blew up")
    _write(1, "shown")
    assert capfd.readouterr().out == "shown"


# ================================
# `capture_messages_from_stream`
# ================================
@pytest.mark.parametrize(
    ("level", "regex", "written", "expected"),
    [
        (
            "INFO",
            None,
            "first\nsecond\nthird\n",
            [("INFO", "first"), ("INFO", "second"), ("INFO", "third")],
        ),
        (
            "DEBUG",
            None,
            "first\n\n   \nsecond\n",
            [("DEBUG", "first"), ("DEBUG", "second")],
        ),
        (
            "INFO",
            r"Fra:\d+ (.*)",
            "Fra:1 Rendering\nnoise\nFra:2 \nFra:3 Done\n",
            [("INFO", "Rendering"), ("INFO", "Done")],
        ),
        (
            "DEBUG",
            r"(\w+): (.*)",
            "warning: low memory\nerror: device lost\ninfo: \n",
            [("WARNING", "low memory"), ("ERROR", "device lost")],
        ),
    ],
    ids=[
        "no_regex_logs_every_line",
        "no_regex_drops_blank_lines",
        "one_group_logs_the_group_and_drops_misses",
        "two_groups_take_the_level_from_the_line",
    ],
)
def test_capture_turns_written_lines_into_records(
    level: str,
    regex: str | None,
    written: str,
    expected: list[tuple[str, str]],
    logger: logging.Logger,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with capture_messages_from_stream(logger, level, regex=regex):
        _write(1, written)
    assert _records(caplog) == expected


@pytest.mark.parametrize(("fd"), [1, 2], ids=["stdout", "stderr"])
def test_capture_logs_the_descriptor_and_keeps_it_off_the_real_stream(
    fd: Literal[1, 2], logger: logging.Logger, caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str]
) -> None:
    with capture_messages_from_stream(logger, fd=fd):
        _write(fd, "captured")
    _write(fd, "shown")
    assert _records(caplog) == [("DEBUG", "captured")]
    out, err = capfd.readouterr()
    assert (out if fd == 1 else err) == "shown"


def test_capture_turns_output_of_child_processes_into_records(
    logger: logging.Logger, caplog: pytest.LogCaptureFixture
) -> None:
    with capture_messages_from_stream(logger):
        _ = subprocess.run(["echo", "from a child"], check=True)
    assert _records(caplog) == [("DEBUG", "from a child")]


def test_capture_restores_the_descriptor_even_when_the_block_raises(
    logger: logging.Logger, capfd: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(RuntimeError), capture_messages_from_stream(logger):
        raise RuntimeError("code blew up")
    _write(1, "shown")
    assert capfd.readouterr().out == "shown"


def test_nested_captures_hand_the_descriptor_back_to_the_outer_one(
    logger: logging.Logger, caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str]
) -> None:
    with capture_messages_from_stream(logger, "INFO"):
        with capture_messages_from_stream(logger, "DEBUG"):
            _write(1, "inner")
        _write(1, "outer")
    _write(1, "shown")

    assert _records(caplog) == [("DEBUG", "inner"), ("INFO", "outer")]
    assert capfd.readouterr().out == "shown"

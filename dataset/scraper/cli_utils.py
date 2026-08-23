from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

logger = logging.getLogger(__name__)

ALL = "ALL"
LOG_LEVELS = sorted(
    logging.getLevelName(level) for level in [logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR]
)

T = TypeVar("T")


@dataclass
class Timer:
    """Holds the wall-clock seconds a 'timed' block took. Only meaningful once the block has exited."""

    elapsed: float = 0.0


@contextmanager
def timed() -> Generator[Timer]:
    timer = Timer()
    start = time.monotonic()
    try:
        yield timer
    finally:
        timer.elapsed = time.monotonic() - start


def existing_directory(value: str) -> Path:
    path = Path(value)
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"{value!r} is not an existing directory")
    return path


def add_log_level_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--log-level",
        type=str.upper,
        choices=LOG_LEVELS,
        default=logging.getLevelName(logging.INFO),
        metavar="LOG_LEVEL",
        help=f"Logging level: {', '.join(LOG_LEVELS)} (default: INFO)",
    )

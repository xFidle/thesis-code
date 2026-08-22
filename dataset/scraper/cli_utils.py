from __future__ import annotations

import argparse
import logging
from enum import StrEnum
from pathlib import Path
from typing import Mapping, TypeVar

from scraper.models import SourceName

logger = logging.getLogger(__name__)

ALL = "ALL"
LOG_LEVELS = sorted(
    logging.getLevelName(level) for level in [logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR]
)

T = TypeVar("T")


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

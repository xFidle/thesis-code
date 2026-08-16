from __future__ import annotations

import argparse
import logging
from enum import StrEnum
from pathlib import Path
from typing import Mapping, TypeVar

logger = logging.getLogger(__name__)

ALL = "ALL"
LOG_LEVELS = sorted(
    logging.getLevelName(level) for level in [logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR]
)

T = TypeVar("T")


class Mode(StrEnum):
    INDIVIDUAL = "INDIVIDUAL"
    COMBINED = "COMBINED"


def add_log_level_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--log-level",
        type=str.upper,
        choices=LOG_LEVELS,
        default=logging.getLevelName(logging.INFO),
        metavar="LOG_LEVEL",
        help=f"Logging level: {', '.join(LOG_LEVELS)} (default: INFO)",
    )


def selected(names: list[str], choices: Mapping[str, T]) -> list[T]:
    if ALL in names:
        if len(names) > 1:
            logger.warning(f"{ALL} selects every choice, ignoring the remaining ones")
        return list(choices.values())
    return [choices[name] for name in dict.fromkeys(names)]

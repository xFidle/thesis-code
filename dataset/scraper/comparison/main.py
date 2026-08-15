from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Callable, cast

from common import LoggerConfig, setup_root_logger
from scraper.comparison.compare import ComparisionResult, compare_against
from scraper.models import SetsCatalog, SourceName

logger = logging.getLogger(__name__)

_ALL = "ALL"
_REFERENCE = SourceName.STONE_WARS
_CANDIDATES = [source for source in sorted(SourceName) if source != _REFERENCE]


def _compare(candidate: SourceName, lists_dir: Path) -> ComparisionResult | None:
    try:
        reference_filename = lists_dir / f"{_REFERENCE.normalize()}.json"
        reference_catalog = SetsCatalog.load(reference_filename)
        candidate_filename = lists_dir / f"{candidate.normalize()}.json"
        candidate_catalog = SetsCatalog.load(candidate_filename)

        result = compare_against(reference_catalog, candidate_catalog)
        logger.info(f"Compared {_REFERENCE.value!r} against {candidate.value!r}: {result.summary}")
        return result

    except FileNotFoundError as e:
        logger.error(f"No scraped list at {e.filename}. Download the lists first using 'scraper.lists.main'")
        return None

    except Exception as e:
        logger.error(f"Failed to compare {_REFERENCE.value!r} against {candidate.value!r}: {e}", exc_info=True)
        return None


def _parse_args() -> argparse.Namespace:
    candidates = sorted([_ALL, *_CANDIDATES])
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "candidates",
        nargs="*",
        choices=candidates,
        metavar="CANDIDATE",
        help=f"Sources checked against the reference: {_ALL}, {', '.join(_CANDIDATES)}",
    )
    parser.add_argument(
        "lists",
        type=str,
        metavar="LISTS_DIR",
        help="Directory holding the scraped '<source>.json' lists",
    )
    parser.add_argument(
        "--output",
        type=str,
        metavar="OUTPUT_DIR",
        help="Directory to write the '<reference>_vs_<candidate>.json' report to",
    )
    parser.add_argument(
        "--log-level",
        choices=[logging.getLevelName(l) for l in [logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR]],
        default="INFO",
        metavar="LOG_LEVEL",
        help="Logging level",
    )
    return parser.parse_args()


def _selected(names: list[str]) -> list[SourceName]:
    if _ALL in names:
        return list(_CANDIDATES)
    seen: set[str] = set()
    return [SourceName(name) for name in names if not (name in seen or seen.add(name))]


def main() -> None:
    args = _parse_args()

    lists = Path(args.lists)

    logger_config = LoggerConfig(level=args.log_level)
    setup_root_logger(logger_config)

    for candidate in _selected(args.candidates):
        result = _compare(candidate, lists)
        if result is None:
            continue

        if args.output:
            output = Path(args.output)
            filename = f"{candidate.normalize()}_vs_{_REFERENCE.normalize()}.json"
            result.save(output / filename)
            logger.info(f"Saved comparison report to {filename}")


if __name__ == "__main__":
    main()

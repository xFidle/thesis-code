from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from common import LoggerConfig, setup_root_logger
from scraper.comparison.compare import compare_against
from scraper.models import SetsCatalog, SourceName

logger = logging.getLogger(__name__)

_ALL = "ALL"
_REFERENCE = SourceName.STONE_WARS
_CANDIDATES = [source for source in sorted(SourceName) if source != _REFERENCE]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare two previously scraped set lists. Reports how many of the reference [STONE_WARS] "
            "source's set IDs the candidate source also holds, and which ones it misses."
        ),
        epilog="Set lists are produced by 'python -m scraper.lists.main'.",
    )
    parser.add_argument(
        "candidates",
        nargs="*",
        choices=[_ALL] + _CANDIDATES,
        metavar="CANDIDATE",
        help=f"Sources checked against the reference: {_ALL}, {', '.join(_CANDIDATES)} (default: {_ALL})",
    )
    parser.add_argument(
        "input",
        type=str,
        metavar="INPUT_DIR",
        help="Directory holding the scraped '<source>.json' lists",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        metavar="OUTPUT_DIR",
        help="Directory to write the '<reference>_vs_<candidate>.json' report to",
    )
    parser.add_argument(
        "--log-level",
        choices=[logging.getLevelName(l) for l in [logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR]],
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
    input_dir: Path = args.input
    output_dir: Path | None = args.output

    reference_name = _REFERENCE.lower()
    reference_filename = input_dir / f"{reference_name}.json"

    logger_config = LoggerConfig(level=args.log_level)
    setup_root_logger(logger_config)

    for candidate_source in _selected(args.candidates):
        candidate_name = candidate_source.lower()
        try:
            logger.info("Comparing %s against %s", _REFERENCE, candidate_source)
            reference = SetsCatalog.load(reference_filename)

            candidate_filename = input_dir / f"{candidate_name}.json"
            candidate = SetsCatalog.load(candidate_filename)

            result = compare_against(reference, candidate)
            if output_dir:
                output_filename = output_dir / f"{reference_name}_vs_{candidate_name}.json"
                result.save(output_filename)
                logger.info("Saved comparison report to %s", output_filename)

        except FileNotFoundError as e:
            logger.error(
                "No scraped list at %s. Download the lists first using 'scraper.lists.main'",
                e.filename,
            )

        except Exception as e:
            logger.error("Failed to compare %s against %s: %s", _REFERENCE, candidate_source, e, exc_info=True)


if __name__ == "__main__":
    main()

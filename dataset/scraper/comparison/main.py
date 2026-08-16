from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import cast

from common import LoggerConfig, setup_root_logger
from scraper.comparison.compare import ComparisionResult, compare_against
from scraper.lists import SOURCES
from scraper.models import SetsCatalog, SourceName, combine_source_names

logger = logging.getLogger(__name__)

_ALL = "ALL"
_REFERENCE = SourceName.STONE_WARS
_CANDIDATES = [SourceName(name) for name in SOURCES if name != _REFERENCE]


class Mode(StrEnum):
    INDIVIDUAL = "INDIVIDUAL"
    COMBINED = "COMBINED"


@dataclass(frozen=True)
class CompareArguments:
    candidates: list[SourceName]
    lists_dir: Path
    output_dir: Path


def _compare(candidate: str, args: CompareArguments) -> ComparisionResult | None:
    reference = combine_source_names(_REFERENCE)
    try:
        reference_catalog = SetsCatalog.load(args.lists_dir / f"{reference}.json")
        candidate_catalog = SetsCatalog.load(args.lists_dir / f"{candidate}.json")
        result = compare_against(reference_catalog, candidate_catalog)
        logger.info(f"Compared {candidate} against {reference}: {result.summary}")
        return result

    except FileNotFoundError as e:
        logger.error(f"No scraped list at {e.filename}. Download the lists first using 'scraper.lists.main'")
        return None

    except Exception as e:
        logger.error(f"Failed to compare {candidate} against {reference}: {e}", exc_info=True)
        return None


def _save(result: ComparisionResult, candidate: str, output_dir: Path) -> None:
    filepath = output_dir / f"{candidate}_vs_{combine_source_names(_REFERENCE)}.json"
    result.save(filepath)
    logger.info(f"Saved comparison report to {filepath}")


def _compare_individual(args: CompareArguments) -> None:
    for candidate in args.candidates:
        name = combine_source_names(candidate)
        result = _compare(name, args)
        if result is None:
            continue

        _save(result, name, args.output_dir)


def _compare_combined(args: CompareArguments) -> None:
    name = combine_source_names(*args.candidates)
    result = _compare(name, args)
    if result is None:
        return

    _save(result, name, args.output_dir)


def _parse_args() -> argparse.Namespace:
    candidates = sorted(_CANDIDATES)
    modes = sorted(list(Mode))
    log_levels = sorted(
        [logging.getLevelName(l).lower() for l in [logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR]]
    )

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidates",
        type=str,
        nargs="*",
        choices=[_ALL] + candidates,
        required=True,
        metavar="CANDIDATE",
        help=f"Sources checked against the reference: {_ALL}, {', '.join(candidates)}",
    )
    parser.add_argument(
        "--mode",
        type=Mode,
        choices=modes,
        required=True,
        metavar="MODE",
        help="Input layout: 'INDIVIDUAL' compares one candidate file at a time; 'COMBINED' compares a single catalog merged from all the candidates",
    )
    parser.add_argument(
        "--lists",
        type=str,
        required=True,
        metavar="LISTS_DIR",
        help="Directory holding the scraped '<source>.json' lists",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        metavar="OUTPUT_DIR",
        help="Directory to write the '<candidate>_vs_<reference>.json' report to",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        choices=log_levels,
        default="INFO",
        metavar="LOG_LEVEL",
        help=f"Logging level: {', '.join(log_levels)} (default: INFO)",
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

    output = Path(args.output)
    output.mkdir(exist_ok=True, parents=True)

    logger_config = LoggerConfig(level=str(args.log_level).upper())
    setup_root_logger(logger_config)

    candidates = _selected(args.candidates)
    compare_args = CompareArguments(candidates, lists, output)

    match cast(Mode, args.mode):
        case Mode.INDIVIDUAL:
            _compare_individual(compare_args)
        case Mode.COMBINED:
            _compare_combined(compare_args)


if __name__ == "__main__":
    main()

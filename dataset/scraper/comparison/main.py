from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from common.logger import LoggerConfig, setup_root_logger
from scraper.cli import ALL, Mode, add_log_level_argument, selected
from scraper.comparison.compare import ComparisionResult, compare_against
from scraper.lists import SOURCES
from scraper.models import SetsCatalog, SourceName, catalog_filename, combine_source_names

logger = logging.getLogger(__name__)

_REFERENCE = SourceName.STONE_WARS
_CANDIDATES = {name: SourceName(name) for name in SOURCES if name != _REFERENCE}


@dataclass(frozen=True)
class CompareArguments:
    candidates: list[SourceName]
    lists_dir: Path
    output_dir: Path


def _compare(candidates: list[SourceName], args: CompareArguments) -> ComparisionResult | None:
    reference = combine_source_names(_REFERENCE)
    candidate = combine_source_names(*candidates)
    try:
        reference_catalog = SetsCatalog.load(args.lists_dir / catalog_filename(_REFERENCE))
        candidate_catalog = SetsCatalog.load(args.lists_dir / catalog_filename(*candidates))
        result = compare_against(reference_catalog, candidate_catalog)
        logger.info(f"Compared {candidate.upper()} against {reference.upper()}: {result.summary}")
        return result

    except FileNotFoundError as e:
        logger.error(f"No scraped list at {e.filename}. Download the lists first using 'scraper.lists.main'")
        return None

    except Exception as e:
        logger.error(f"Failed to compare {candidate.upper()} against {reference.upper()}: {e}", exc_info=True)
        return None


def _save(result: ComparisionResult, candidates: list[SourceName], output_dir: Path) -> None:
    filepath = output_dir / f"{combine_source_names(*candidates)}_vs_{combine_source_names(_REFERENCE)}.json"
    result.save(filepath)
    logger.info(f"Saved comparison report to {filepath}")


def _compare_individual(args: CompareArguments) -> None:
    for candidate in args.candidates:
        result = _compare([candidate], args)
        if result is None:
            continue

        _save(result, [candidate], args.output_dir)


def _compare_combined(args: CompareArguments) -> None:
    result = _compare(args.candidates, args)
    if result is None:
        return

    _save(result, args.candidates, args.output_dir)


def existing_directory(value: str) -> Path:
    path = Path(value)
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"{value!r} is not an existing directory")
    return path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="scraper.comparison.main",
        description=f"Compare the scraped lists of sets against the {_REFERENCE} reference list.",
    )
    parser.add_argument(
        "--candidates",
        type=str.upper,
        nargs="+",
        choices=[ALL, *_CANDIDATES],
        default=[ALL],
        metavar="CANDIDATE",
        help=f"Sources checked against the reference: {ALL}, {', '.join(_CANDIDATES)} (default: {ALL})",
    )
    parser.add_argument(
        "--mode",
        type=str.upper,
        choices=sorted(Mode),
        required=True,
        metavar="MODE",
        help=f"Input layout: {Mode.INDIVIDUAL} compares one candidate list at a time, {Mode.COMBINED} compares a single list merged from all the candidates",
    )
    parser.add_argument(
        "--lists",
        type=existing_directory,
        required=True,
        metavar="LISTS_DIR",
        help="Directory holding the scraped '<source>.json' lists",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        metavar="OUTPUT_DIR",
        help="Directory to write the '<candidate>_vs_<reference>.json' report to",
    )
    add_log_level_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    output: Path = args.output
    output.mkdir(exist_ok=True, parents=True)

    logger_config = LoggerConfig(level=args.log_level)
    setup_root_logger(logger_config)

    candidates = selected(args.candidates, _CANDIDATES)
    compare_args = CompareArguments(candidates, args.lists, output)

    match Mode(args.mode):
        case Mode.INDIVIDUAL:
            _compare_individual(compare_args)
        case Mode.COMBINED:
            _compare_combined(compare_args)


if __name__ == "__main__":
    main()

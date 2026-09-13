from __future__ import annotations

import argparse
import functools
import logging
import sys
from enum import StrEnum
from pathlib import Path

from common.cli_utils import ALL, add_log_level_argument, existing_directory
from common.logger import LoggerConfig, setup_root_logger
from common.runner import Action, run_stage
from scraper.comparison import action
from scraper.models import SetsCatalog, SourceName

logger = logging.getLogger(__name__)


class Mode(StrEnum):
    INDIVIDUAL = "INDIVIDUAL"
    COMBINED = "COMBINED"


def _shared_options() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--reference",
        type=str.upper,
        choices=[*SourceName],
        default=SourceName.STONE_WARS,
        metavar="REFERENCE",
        help=f"Source the others are compared against: {', '.join(SourceName)} (default: {SourceName.STONE_WARS})",
    )
    shared.add_argument(
        "--candidates",
        type=str.upper,
        nargs="+",
        choices=[ALL, *SourceName],
        default=[ALL],
        metavar="CANDIDATE",
        help=f"Sources checked against the reference: {ALL}, {', '.join(SourceName)} (default: {ALL})",
    )
    shared.add_argument(
        "--lists",
        type=existing_directory,
        required=True,
        metavar="LISTS_DIR",
        help="Directory holding the scraped '<source>.json' lists",
    )
    shared.add_argument(
        "--output",
        type=Path,
        required=True,
        metavar="OUTPUT_DIR",
        help="Directory to write the '<candidate>_vs_<reference>.json' report to",
    )
    add_log_level_argument(shared)
    return shared


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="compare",
        description="Compare the scraped lists of sets against the reference list.",
    )
    modes = parser.add_subparsers(dest="mode", required=True, metavar="MODE")
    shared = _shared_options()

    _ = modes.add_parser(
        Mode.INDIVIDUAL,
        parents=[shared],
        help="Compare one candidate list at a time",
    )

    _ = modes.add_parser(
        Mode.COMBINED,
        parents=[shared],
        help="Compare a single list merged from all the candidates",
    )

    return parser.parse_args()


def _resolve_candidates(args: argparse.Namespace) -> list[SourceName]:
    candidates = [*SourceName] if ALL in args.candidates else [SourceName(name) for name in args.candidates]
    return [candidate for candidate in candidates if candidate != args.reference]


def _resolve_catalogs(args: argparse.Namespace, candidates: list[SourceName]) -> list[SetsCatalog]:
    catalogs = [SetsCatalog.load(args.lists / candidate.catalog_filename) for candidate in candidates]
    match Mode(args.mode):
        case Mode.INDIVIDUAL:
            return catalogs
        case Mode.COMBINED:
            return [sum(catalogs, SetsCatalog.default())]


def _resolve_action(args: argparse.Namespace, reference: SetsCatalog) -> Action[SetsCatalog]:
    args.output.mkdir(exist_ok=True, parents=True)
    return functools.partial(action.compare, reference, args.output)


def main() -> int:
    args = _parse_args()
    setup_root_logger(LoggerConfig(level=args.log_level))

    try:
        reference = SetsCatalog.load(args.lists / SourceName(args.reference).catalog_filename)
        catalogs = _resolve_catalogs(args, _resolve_candidates(args))
    except FileNotFoundError as e:
        logger.error(
            f"No scraped list at {e.filename}. Download the lists first using 'uv run lists --sources {e.filename}'"
        )
        return 1

    return run_stage(
        catalogs,
        _resolve_action(args, reference),
        errors=(OSError,),
        label="Comparison",
        describe=lambda catalog: catalog.name,
    )


if __name__ == "__main__":
    sys.exit(main())

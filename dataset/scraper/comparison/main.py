from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from common.logger import LoggerConfig, setup_root_logger
from scraper.cli_utils import ALL, add_log_level_argument, timed
from scraper.comparison import compare_against
from scraper.models import SetsCatalog, SourceName, combine_source_names

logger = logging.getLogger(__name__)


class Mode(StrEnum):
    INDIVIDUAL = "INDIVIDUAL"
    COMBINED = "COMBINED"


@dataclass(frozen=True)
class CompareArguments:
    reference: SourceName
    candidates: list[SourceName]
    lists_dir: Path
    output_dir: Path


@dataclass(frozen=True)
class CatalogBundle:
    name: str
    catalog: SetsCatalog


def _load_bundle_guarded(names: list[SourceName], lists_dir: Path) -> CatalogBundle | None:
    name = combine_source_names(*names)
    try:
        catalogs = [SetsCatalog.load(lists_dir / source.catalog_filename) for source in names]
        return CatalogBundle(name=name, catalog=sum(catalogs, SetsCatalog.default()))

    except FileNotFoundError as e:
        logger.error(
            f"No scraped list at {e.filename}. Download the lists first using 'uv run lists --sources {e.filename}'"
        )
        return None


def _compare(reference_bundle: CatalogBundle, candidate_bundle: CatalogBundle, output_dir: Path) -> None:
    result = compare_against(reference_bundle.catalog, candidate_bundle.catalog)
    logger.info(f"Compared {candidate_bundle.name} against {reference_bundle.name}: {result.summary}")

    filepath = output_dir / f"{candidate_bundle.name}_vs_{reference_bundle.name}.json".lower()
    result.save(filepath)
    logger.info(f"Saved comparison report under {filepath}")


def _compare_individual(args: CompareArguments) -> int:
    logger.debug(f"Comparing {', '.join(args.candidates)} against {args.reference} one by one, into {args.output_dir}")

    reference_bundle = _load_bundle_guarded([args.reference], args.lists_dir)
    if reference_bundle is None:
        return 1

    successes, failures = 0, 0
    with timed() as timer:
        for candidate in args.candidates:
            candidate_bundle = _load_bundle_guarded([candidate], args.lists_dir)
            if candidate_bundle is None:
                failures += 1
                continue
            _compare(reference_bundle, candidate_bundle, args.output_dir)
            successes += 1

    logger.info(
        f"Comparison results ({Mode.INDIVIDUAL}): successes={successes} failures={failures} in {timer.elapsed:.1f}s"
    )
    return 1 if failures > 0 else 0


def _compare_combined(args: CompareArguments) -> int:
    logger.debug(f"Comparing {', '.join(args.candidates)} combined against {args.reference}, into {args.output_dir}")

    successes, failures = 0, 0
    with timed() as timer:
        reference_bundle = _load_bundle_guarded([args.reference], args.lists_dir)
        candidate_bundle = _load_bundle_guarded(args.candidates, args.lists_dir)

        if reference_bundle is None or candidate_bundle is None:
            failures += 1
        else:
            _compare(reference_bundle, candidate_bundle, args.output_dir)
            successes += 1

    logger.info(
        f"Comparison results ({Mode.COMBINED}): successes={successes} failures={failures} in {timer.elapsed:.1f}s"
    )
    return 1 if failures > 0 else 0


def existing_directory(value: str) -> Path:
    path = Path(value)
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"{value!r} is not an existing directory")
    return path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="compare",
        description="Compare the scraped lists of sets against the reference list.",
    )
    parser.add_argument(
        "--reference",
        type=str.upper,
        choices=[*SourceName],
        default=SourceName.STONE_WARS,
        metavar="REFERENCE",
        help=f"Source the others are compared against: {', '.join(SourceName)} (default: {SourceName.STONE_WARS})",
    )
    parser.add_argument(
        "--candidates",
        type=str.upper,
        nargs="+",
        choices=[ALL, *SourceName],
        default=[ALL],
        metavar="CANDIDATE",
        help=f"Sources checked against the reference: {ALL}, {', '.join(SourceName)} (default: {ALL})",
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


def main() -> int:
    args = _parse_args()

    logger_config = LoggerConfig(level=args.log_level)
    setup_root_logger(logger_config)

    output: Path = args.output
    output.mkdir(exist_ok=True, parents=True)

    reference = SourceName(args.reference)
    candidates = [SourceName(name) for name in args.candidates] if ALL not in args.candidates else [*SourceName]
    compare_args = CompareArguments(reference, [c for c in candidates if c not in reference], args.lists, output)

    match Mode(args.mode):
        case Mode.INDIVIDUAL:
            return _compare_individual(compare_args)
        case Mode.COMBINED:
            return _compare_combined(compare_args)


if __name__ == "__main__":
    sys.exit(main())

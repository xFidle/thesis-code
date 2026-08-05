from __future__ import annotations

import argparse
import json
import logging
from ast import Set
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import scripts.logger  # noqa: F401
from scripts.examine.models import SetOverview, SourceName

logger = logging.getLogger(__name__)


@dataclass
class ComparisionRecord:
    count: int
    percent: float
    data: set[str]


@dataclass
class ComparisionResult:
    common: ComparisionRecord
    missing: ComparisionRecord

    def write_report(self, filename: Path) -> None:
        with open(filename) as file_handle:
            default_fn: Callable[[str | set[str]], list[str] | str] = lambda o: (
                sorted(o) if isinstance(o, set) else str(o)
            )
            json.dump(asdict(self), file_handle, indent=2, default=default_fn)


def _load(filename: Path) -> list[SetOverview]:
    with open(filename) as file_handle:
        return [SetOverview(**item) for item in json.load(file_handle)]


def _compare_against(reference: list[SetOverview], candidate: list[SetOverview]) -> ComparisionResult:
    reference_ids = {set.id for set in reference}
    candidate_ids = {set.id for set in candidate}

    intersection = reference_ids & candidate_ids
    intersection_percent = len(intersection) / len(reference_ids) * 100 if reference_ids else 0.0
    common = ComparisionRecord(
        count=len(intersection),
        percent=intersection_percent,
        data=intersection,
    )
    logger.info(
        "Found %d of %d reference sets in candidate (%.2f%%)",
        common.count,
        len(reference_ids),
        common.percent,
    )

    difference = reference_ids - candidate_ids
    difference_percent = len(difference) / len(reference_ids) * 100 if reference_ids else 0.0
    missing = ComparisionRecord(
        count=len(difference),
        percent=difference_percent,
        data=difference,
    )
    logger.info(
        "Missing %d of %d reference sets from candidate (%.2f%%)",
        missing.count,
        len(reference_ids),
        missing.percent,
    )

    return ComparisionResult(common=common, missing=missing)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare two previously scraped set lists. Reports how many of the reference [STONE_WARS] "
            "source's set IDs the candidate source also holds, and which ones it misses."
        ),
        epilog="Set lists are produced by 'python -m scripts.examine.scrape_lists'.",
    )
    parser.add_argument(
        "candidate",
        type=SourceName,
        choices=[SourceName.LDD, SourceName.LDR],
        metavar="CANDIDATE",
        help=f"Source checked against the reference, one of: {', '.join([SourceName.LDD, SourceName.LDR])}",
    )
    parser.add_argument(
        "input",
        type=Path,
        metavar="INPUT_DIR",
        help="Directory holding the scraped '<source>.json' lists",
    )
    parser.add_argument(
        "--output",
        type=Path,
        metavar="OUTPUT_DIR",
        help="Directory to write the '<reference>_vs_<candidate>.json' report to",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    try:
        input_dir = Path(args.input)
        refrence_name = SourceName.STONE_WARS.lower()
        candidate_name = args.candidate.lower()

        refrence_filename = input_dir / f"{refrence_name}.json"
        refrence = _load(refrence_filename)

        candidate_filename = input_dir / f"{candidate_name}.json"
        candidate = _load(candidate_filename)

        result = _compare_against(refrence, candidate)
        if args.output:
            output_dir = Path(args.output)
            output_filename = output_dir / f"{refrence_name}_vs_{candidate_name}.json"
            result.write_report(output_filename)
            logger.info("Saved comparison report to %s", output_filename)

    except FileNotFoundError as e:
        logger.error(
            "No scraped list at %s. Download the lists first using 'scripts.examine.scrape_lists'",
            e.filename,
        )

    except Exception as e:
        logger.error("Failed to compare %s against %s: %s", args.reference, args.candidate, e, exc_info=True)


if __name__ == "__main__":
    main()

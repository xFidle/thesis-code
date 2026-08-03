from __future__ import annotations

import argparse
import logging
from ast import Set
from pathlib import Path
from typing import Callable

import scripts.logger  # noqa: F401
from scripts.examine.scrape_lists import SetOverview, SourceName

logger = logging.getLogger(__name__)


def _load(source: SourceName, directory: Path) -> list[SetOverview]:
    raise NotImplementedError


def _download(source: SourceName) -> list[SetOverview]:
    raise NotImplementedError


def _compare(first: list[SetOverview], second: list[SetOverview]) -> None:
    raise NotImplementedError


def _parse_args() -> argparse.Namespace:
    sources = sorted(SourceName)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "first",
        choices=sources,
        metavar="SOURCE",
        help=f"First source to compare: {', '.join(sources)}",
    )
    parser.add_argument(
        "second",
        choices=sources,
        metavar="SOURCE",
        help=f"Second source to compare: {', '.join(sources)}",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--download",
        action="store_true",
        help="Scrape the sources into a temporary directory instead of reading saved results",
    )
    group.add_argument(
        "--directory",
        metavar="DIR",
        help="Directory holding previously saved results",
    )
    return parser.parse_args()


def _write_report() -> None:
    raise NotImplementedError


def main() -> None:
    args = _parse_args()

    _get: Callable[[SourceName], list[SetOverview]] = lambda x: (
        _load(x, args.directory) if args.directory else _download(x)
    )

    first = _get(args.first)
    second = _get(args.second)
    logger.info(f"Comparing {len(first)} sets from {args.first} with {len(second)} sets from {args.second}")

    _compare(first, second)
    _write_report()


if __name__ == "__main__":
    main()

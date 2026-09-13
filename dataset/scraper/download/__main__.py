from __future__ import annotations

import argparse
import asyncio
import functools
import logging
import sys
from pathlib import Path

from common.cli_utils import ALL, add_log_level_argument, existing_directory
from common.logger import LoggerConfig, scoped_logger, setup_root_logger
from common.runner import AsyncAction, run_stage_async
from scraper.download import Downloader, action, get_downloader_by_name
from scraper.download.exceptions import DownloadError
from scraper.models import SetsCatalog, SourceName

logger = logging.getLogger(__name__)

_DOWNLOADABLE = [name for name in SourceName if name != SourceName.STONE_WARS]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="download",
        description=(
            "Download the models of the sets held by the reference source. "
            "Sources are tried in the order they are given, and a set already "
            "present in the output directory is never fetched twice."
        ),
    )
    parser.add_argument(
        "--reference",
        type=str.upper,
        choices=[*SourceName],
        default=SourceName.STONE_WARS,
        metavar="REFERENCE",
        help=f"Source whose sets decide what gets downloaded: {', '.join(SourceName)} (default: {SourceName.STONE_WARS})",
    )
    parser.add_argument(
        "--downloaders",
        type=str.upper,
        nargs="+",
        choices=[ALL, *_DOWNLOADABLE],
        default=[SourceName.EUROBRICKS_LDR],
        metavar="DOWNLOADERS",
        help=f"Sources to download the models from, most preferred first: {ALL}, {', '.join(_DOWNLOADABLE)} (default: {SourceName.EUROBRICKS_LDR})",
    )
    parser.add_argument(
        "--lists",
        type=existing_directory,
        required=True,
        metavar="LISTS_DIR",
        help="Directory holding the scraped '<source>.json' lists that map sets to their model URLs",
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--dry-run",
        action="store_true",
        help="Run downloader in dry-run mode",
    )
    group.add_argument(
        "--output",
        type=Path,
        metavar="OUTPUT_DIR",
        help="Output directory where downloaded models are saved, one file per set",
    )

    add_log_level_argument(parser)
    return parser.parse_args()


def _resolve_downloaders(args: argparse.Namespace) -> list[Downloader]:
    names = [*_DOWNLOADABLE] if ALL in args.downloaders else [SourceName(name) for name in args.downloaders]
    return [get_downloader_by_name(name)(SetsCatalog.load(args.lists / name.catalog_filename)) for name in names]


def _resolve_action(args: argparse.Namespace, reference: SetsCatalog) -> AsyncAction[Downloader]:
    if args.dry_run:
        return functools.partial(action.dry_run, reference, set[str]())

    args.output.mkdir(exist_ok=True, parents=True)
    return functools.partial(action.download, reference, args.output)


async def _run(args: argparse.Namespace) -> int:
    try:
        reference = SetsCatalog.load(args.lists / SourceName(args.reference).catalog_filename)
    except FileNotFoundError as e:
        logger.error(
            f"No scraped list at {e.filename}. Download the lists first using 'uv run lists --sources {e.filename}'"
        )
        return 1

    return await run_stage_async(
        _resolve_downloaders(args),
        _resolve_action(args, reference),
        errors=(DownloadError,),
        label="Download",
        describe=lambda downloader: str(downloader.NAME),
    )


def main() -> int:
    args = _parse_args()
    setup_root_logger(LoggerConfig(level=args.log_level))

    if args.dry_run:
        with scoped_logger(logger, "DRY-RUN"):
            return asyncio.run(_run(args))

    return asyncio.run(_run(args))


if __name__ == "__main__":
    sys.exit(main())

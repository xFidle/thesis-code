from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from common.cli_utils import ALL, add_log_level_argument, existing_directory
from common.logger import LoggerConfig, LoggerScope, setup_root_logger
from common.timer import timed
from scraper.comparison import compare_against
from scraper.download import Downloader, get_downloader_by_name
from scraper.download.exceptions import DownloadError
from scraper.models import SetsCatalog, SourceName

logger = logging.getLogger(__name__)

_DOWNLOADABLE = [name for name in SourceName if name != SourceName.STONE_WARS]


@dataclass(frozen=True)
class DownloadArgs:
    reference: SourceName
    downloader_names: list[SourceName]
    lists_dir: Path
    dry_run: bool
    output_dir: Path | None


def _load_catalogs_guarded(args: DownloadArgs) -> tuple[SetsCatalog, list[SetsCatalog]] | None:
    downloader_catalogs: list[SetsCatalog] = []
    try:
        reference_catalog = SetsCatalog.load(args.lists_dir / args.reference.catalog_filename)
        for downloader_name in args.downloader_names:
            catalog = SetsCatalog.load(args.lists_dir / downloader_name.catalog_filename)
            downloader_catalogs.append(catalog)
        return reference_catalog, downloader_catalogs

    except FileNotFoundError as e:
        logger.error(
            f"No scraped list at {e.filename}. Download the lists first using 'uv run lists --sources {e.filename}'"
        )
        return None


def _pending_downloads(
    already_downloaded: set[str],
    reference_catalog: SetsCatalog,
    downloader_names: list[SourceName],
    downloader_catalogs: list[SetsCatalog],
) -> Iterator[tuple[Downloader, list[str]]]:
    for downloader_name, catalog in zip(downloader_names, downloader_catalogs):
        comparison = compare_against(reference_catalog, catalog)
        downloader = get_downloader_by_name(downloader_name)(catalog)

        yield downloader, sorted(comparison.common.data - already_downloaded)


async def _download(args: DownloadArgs) -> int:
    catalogs = _load_catalogs_guarded(args)
    if catalogs is None:
        return 1

    refrence_catalog, downloader_catalogs = catalogs

    successes, aborted = 0, 0
    with timed() as t1:
        assert args.output_dir is not None, "Missing output dir; every run but a dry-run should have --output attached"
        present = {f.stem for f in args.output_dir.iterdir() if f.is_file()}

        for downloader, sets_to_download in _pending_downloads(
            present, refrence_catalog, args.downloader_names, downloader_catalogs
        ):
            try:
                downloader.logger.info(f"Downloading {len(sets_to_download)} to fill missing data in reference")
                with timed() as t2:
                    metadata = await downloader.download_batch(sets_to_download, args.output_dir)

                downloader.logger.info(f"Downloaded from {downloader.NAME} in {t2.elapsed:.1f}s: {metadata.summary}")
                successes += 1

            except DownloadError as e:
                downloader.logger.error(f"Aborted: {e}")
                aborted += 1

            finally:
                present |= {f.stem for f in args.output_dir.iterdir() if f.is_file()}

    logger.info(
        f"Download results: downloaders_successed={successes} downloaders_aborted={aborted} in {t1.elapsed:.1f}s"
    )
    return 1 if aborted > 0 else 0


async def _dry_run(args: DownloadArgs) -> int:
    catalogs = _load_catalogs_guarded(args)
    if catalogs is None:
        return 1

    refrence_catalog, downloader_catalogs = catalogs

    present = set[str]()
    for downloader, sets_to_download in _pending_downloads(
        present, refrence_catalog, args.downloader_names, downloader_catalogs
    ):
        downloader.logger.info(f"Would download {len(sets_to_download)} to fill missing data in reference")
        downloaded_ids = await downloader.dry_run(sets_to_download)
        present |= set(downloaded_ids)

    return 0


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


def main() -> int:
    args = _parse_args()

    logger_config = LoggerConfig(args.log_level)
    setup_root_logger(logger_config)
    if args.dry_run:
        LoggerScope.add(logger, "DRY-RUN")

    if args.output is not None:
        output = Path(args.output)
        output.mkdir(exist_ok=True, parents=True)
    else:
        output = None

    reference = SourceName(args.reference)
    downloaders = [SourceName(name) for name in args.downloaders] if ALL not in args.downloaders else [*_DOWNLOADABLE]

    args = DownloadArgs(reference, downloaders, args.lists, args.dry_run, output)
    return asyncio.run(_dry_run(args) if args.dry_run else _download(args))


if __name__ == "__main__":
    sys.exit(main())

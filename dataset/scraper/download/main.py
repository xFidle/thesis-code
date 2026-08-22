from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

from common.logger import LoggerConfig, setup_root_logger
from scraper.cli_utils import ALL, add_log_level_argument, existing_directory
from scraper.comparison import compare_against
from scraper.download import Downloader, get_downloader_by_name
from scraper.models import SetsCatalog, SourceName

logger = logging.getLogger(__name__)

_DOWNLOADABLE = [name for name in SourceName if name != SourceName.STONE_WARS]
_ERROR_CODE = 1


@dataclass(frozen=True)
class DownloadArgs:
    reference: SourceName
    downloader_names: list[SourceName]
    lists_dir: Path
    output_dir: Path


def _load_catalogs(args: DownloadArgs) -> tuple[SetsCatalog, list[SetsCatalog]] | None:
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

    except Exception as e:
        logger.error(f"Failed to load the catalog: {e}", exc_info=True)
        return None


def _download(downloader: Downloader, url: str, set_id: str, output_dir: Path) -> bool:
    try:
        downloader.download(url, set_id, output_dir)
        return True

    except Exception as e:
        downloader.logger.error(f"Failed to download {set_id}: {e}", exc_info=True)
        return False


def _download_individual(args: DownloadArgs) -> int:
    catalogs = _load_catalogs(args)
    if catalogs is None:
        return _ERROR_CODE

    reference_catalog, downloader_catalogs = catalogs
    initial_directory_content = {f.stem for f in args.output_dir.iterdir() if f.is_file()}

    successes, failures = 0, 0
    downloaded = set[str]()
    for downloader_name, catalog in zip(args.downloader_names, downloader_catalogs):
        catalog_as_dict = {set.id: set for set in catalog.sets}
        comparison_result = compare_against(reference_catalog, catalog)
        downloader = get_downloader_by_name(downloader_name)

        sets_to_download: list[str] = [
            set_id
            for set_id in comparison_result.common.data
            if set_id not in downloaded and set_id not in initial_directory_content
        ]
        downloader.logger.info(f"Downloading {len(sets_to_download)} sets to fill missing reference")

        for set_id in sets_to_download:
            url = catalog_as_dict[set_id].url
            assert url is not None

            if not _download(downloader, url, set_id, args.output_dir):
                failures += 1
                continue

            downloaded.add(set_id)
            successes += 1

    logger.info(f"Downloading results: successes={successes} failures={failures}")
    return 1 if failures > 0 else 0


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
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        metavar="OUTPUT_DIR",
        help="Output directory where downloaded models are saved, one file per set",
    )
    add_log_level_argument(parser)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()

    output = Path(args.output)
    output.mkdir(exist_ok=True, parents=True)

    logger_config = LoggerConfig(args.log_level)
    setup_root_logger(logger_config)

    reference = SourceName(args.reference)
    downloaders = [SourceName(name) for name in args.downloaders] if ALL not in args.downloaders else [*_DOWNLOADABLE]

    args = DownloadArgs(reference, downloaders, args.lists, output)
    return _download_individual(args)


if __name__ == "__main__":
    main()

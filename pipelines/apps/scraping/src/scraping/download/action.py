from __future__ import annotations

import logging
from pathlib import Path

from common.runner import UNFLAGGED
from common.timer import timed
from scraping.comparison.compare import compare_against
from scraping.download.downloader import Downloader
from scraping.models import SetsCatalog

logger = logging.getLogger(__name__)


def _downloaded_set_ids(output_dir: Path) -> set[str]:
    return {f.stem for f in output_dir.iterdir() if f.is_file()}


async def download(reference: SetsCatalog, output_dir: Path, downloader: Downloader) -> bool:
    already_downloaded = _downloaded_set_ids(output_dir)
    sets_to_download = sorted(compare_against(reference, downloader.catalog).common.data - already_downloaded)

    downloader.logger.info(f"Downloading {len(sets_to_download)} to fill missing data in reference")
    with timed() as timer:
        metadata = await downloader.download_batch(sets_to_download, output_dir)

    downloader.logger.info(f"Downloaded from {downloader.NAME} in {timer.elapsed:.1f}s: {metadata.summary}")
    return UNFLAGGED


async def dry_run(reference: SetsCatalog, would_fetch: set[str], downloader: Downloader) -> bool:
    sets_to_download = sorted(compare_against(reference, downloader.catalog).common.data - would_fetch)
    downloader.logger.info(f"Would download {len(sets_to_download)} to fill missing data in reference")
    would_fetch |= set(await downloader.dry_run(sets_to_download))
    return UNFLAGGED

from __future__ import annotations

import logging
from pathlib import Path

import requests

from common.timer import timed
from scraping.lists.source import Source

logger = logging.getLogger(__name__)

SKIP_RATE_WARNING_THRESHOLD = 0.25


def scrape(session: requests.Session, output_dir: Path, source: Source) -> bool:
    source.logger.info(f"Scraping {source.URL!r}")
    with timed() as timer:
        result = source.scrape(session)
    source.logger.info(f"Scraped {source.URL!r} in {timer.elapsed:.1f}s: {result.summary}")

    filepath = output_dir / source.NAME.catalog_filename
    result.catalog.save(filepath)
    source.logger.info(f"Saved catalog under {filepath}")

    is_flagged = result.metadata.skip_rate > SKIP_RATE_WARNING_THRESHOLD
    if is_flagged:
        source.logger.warning(
            f"Skipped {result.metadata.skip_rate:.1%} of the rows at {source.URL!r}, "
            f"above the {SKIP_RATE_WARNING_THRESHOLD:.0%} threshold: the selectors may be stale"
        )
    return is_flagged

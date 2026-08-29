from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import requests
from fake_useragent import UserAgent

from common.logger import LoggerConfig, setup_root_logger
from scraper.cli_utils import ALL, add_log_level_argument
from scraper.exceptions import HTMLError
from scraper.lists import Source, get_source_by_name
from scraper.models import SourceName
from scraper.timer import timed

logger = logging.getLogger(__name__)

SKIP_RATE_WARNING_THRESHOLD = 0.25


@dataclass(frozen=True)
class ScrapeArguments:
    source_names: list[SourceName]
    session: requests.Session
    output_dir: Path


def _scrape(args: ScrapeArguments) -> int:
    logger.info(f"Scraping {', '.join(args.source_names)} into {args.output_dir}")

    successes, failures = 0, 0
    with timed() as timer:
        for name in args.source_names:
            source = get_source_by_name(name)
            if not _scrape_guarded(source(), args.session, args.output_dir):
                failures += 1
                continue
            successes += 1

    logger.info(f"Scraping results: successes={successes} failures={failures} in {timer.elapsed:.1f}s")
    return 1 if failures > 0 else 0


def _scrape_guarded(source: Source, session: requests.Session, output_dir: Path) -> bool:
    try:
        source.logger.info(f"Scraping {source.URL!r}")
        with timed() as timer:
            result = source.scrape(session)
        source.logger.info(f"Scraped {source.URL!r} in {timer.elapsed:.1f}s: {result.summary}")

        if result.catalog.unique_count == 0:
            source.logger.error(f"Scraped {source.URL!r} but found no sets at all")
            return False

        skip_rate = result.metadata.skip_rate
        if skip_rate > SKIP_RATE_WARNING_THRESHOLD:
            source.logger.warning(
                f"Skipped {skip_rate:.1%} of the rows at {source.URL!r}, "
                f"above the {SKIP_RATE_WARNING_THRESHOLD:.0%} threshold: the selectors may be stale"
            )

        filepath = output_dir / source.NAME.catalog_filename
        result.catalog.save(filepath)
        source.logger.info(f"Saved catalog under {filepath}")
        return True

    except HTMLError as e:
        source.logger.error(f"Markup of {source.URL!r} no longer matches the selectors: {e}")
        return False

    except requests.RequestException as e:
        source.logger.error(f"Could not reach {source.URL!r}: {e}")
        return False


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="lists",
        description="Scrape the lists of sets published by the supported sources.",
    )
    parser.add_argument(
        "--sources",
        type=str.upper,
        nargs="+",
        choices=[ALL, *SourceName],
        default=[ALL],
        metavar="SOURCE",
        help=f"Sources to scrape: {ALL}, {', '.join(SourceName)} (default: {ALL})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        metavar="OUTPUT_DIR",
        help="Output directory where fetched list of sets is saved",
    )
    add_log_level_argument(parser)
    return parser.parse_args()


def main() -> int:
    """
    Console entry point of the 'lists' stage, which produces the '<source>.json' catalogs every later stage reads.
    Owns process-wide setup (logging, output directory, shared HTTP session) so the scrapers stay free of it.
    """
    args = _parse_args()

    logger_config = LoggerConfig(level=args.log_level)
    setup_root_logger(logger_config)

    output: Path = args.output
    output.mkdir(exist_ok=True, parents=True)

    with requests.Session() as session:
        ua = UserAgent()
        session.headers["User-Agent"] = str(ua.chrome)

        sources = [SourceName(name) for name in args.sources] if ALL not in args.sources else [*SourceName]
        args = ScrapeArguments(sources, session, output)
        return _scrape(args)


if __name__ == "__main__":
    sys.exit(main())

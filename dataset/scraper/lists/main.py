from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import requests
from fake_useragent import UserAgent

from common.logger import LoggerConfig, setup_root_logger
from scraper.cli import ALL, add_log_level_argument, selected
from scraper.exceptions import HTMLError
from scraper.lists import SOURCES, Source
from scraper.models import ScrapeResult, SourceName

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScrapeArguments:
    sources: list[type[Source]]
    session: requests.Session
    output_dir: Path


def _scrape_individual(args: ScrapeArguments) -> int:
    successes, failures = 0, 0
    for source_type in args.sources:
        source = source_type()
        if not _scrape(source, args.session, args.output_dir):
            failures += 1
            continue
        successes += 1

    logger.info(f"Scraping results: successes={successes} failures={failures}")
    return failures


def _scrape(source: Source, session: requests.Session, output_dir: Path) -> bool:
    try:
        result = source.scrape(session)
        source.logger.info(f"Scraped {source.URL!r}: {result.summary}")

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

    except Exception as e:
        source.logger.error(f"Encountered unknown error: {e}", exc_info=True)
        return False


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="scraper.lists.main",
        description="Scrape the lists of sets published by the supported sources.",
    )
    parser.add_argument(
        "--sources",
        type=str.upper,
        nargs="+",
        choices=[ALL, *SOURCES],
        default=[ALL],
        metavar="SOURCE",
        help=f"Sources to scrape: {ALL}, {', '.join(SOURCES)} (default: {ALL})",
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


def main() -> None:
    args = _parse_args()

    output: Path = args.output
    output.mkdir(exist_ok=True, parents=True)

    logger_config = LoggerConfig(level=args.log_level)
    setup_root_logger(logger_config)

    with requests.Session() as session:
        ua = UserAgent()
        session.headers["User-Agent"] = str(ua.chrome)

        sources = selected(args.sources, SOURCES)
        args = ScrapeArguments(sources, session, output)
        _scrape_individual(args)


if __name__ == "__main__":
    main()

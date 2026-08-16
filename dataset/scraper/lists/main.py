from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from enum import StrEnum
from functools import reduce
from pathlib import Path

import requests

from common.logger import LoggerConfig, setup_root_logger
from scraper.cli import ALL, Mode, add_log_level_argument, selected
from scraper.exceptions import HTMLError
from scraper.lists import SOURCES, Source
from scraper.models import ScrapeResult, SourceName, combine_source_names, merge_scrape_result

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScrapeArguments:
    sources: list[type[Source]]
    session: requests.Session
    output_dir: Path


def _scrape(source: Source, session: requests.Session) -> ScrapeResult | None:
    try:
        result = source.scrape(session)
        source.logger.info(f"Scraped {source.URL!r}: {result.summary}")
        return result

    except HTMLError as e:
        source.logger.warning(f"Markup of {source.URL!r} no longer matches the selectors: {e}")
        return None

    except requests.RequestException as e:
        source.logger.error(f"Could not reach {source.URL!r}: {e}")
        return None

    except Exception as e:
        source.logger.error(f"Encountered unknown error: {e}", exc_info=True)
        return None


def _scrape_individual(args: ScrapeArguments) -> None:
    for source in args.sources:
        source = source()
        result = _scrape(source, args.session)
        if result is None:
            continue

        filepath = args.output_dir / f"{combine_source_names(source.NAME)}.json"
        result.catalog.save(filepath)
        source.logger.info(f"Saved scrape catalog to {filepath!r}")


def _scrape_combined(args: ScrapeArguments) -> None:
    # Skipp STONE_WARS as it is considered as refrenece
    sources = [s for s in args.sources if s.NAME != SourceName.STONE_WARS]
    results = [r for source in sources if (r := _scrape(source(), args.session)) is not None]

    combined = reduce(lambda s1, s2: merge_scrape_result(s1, s2), results, ScrapeResult.default())
    logger.info(f"Merged sources {' '.join(s.NAME for s in sources)} into one catalog: {combined.summary}")

    filepath = args.output_dir / f"{combine_source_names(*[s.NAME for s in sources])}.json"
    combined.catalog.save(filepath)
    logger.info(f"Saved results to {filepath}")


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
        "--mode",
        type=str.upper,
        choices=sorted(Mode),
        required=True,
        metavar="MODE",
        help=f"Output layout: {Mode.INDIVIDUAL} writes one file per source, {Mode.COMBINED} merges all the sources into a single catalog file",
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
        sources = selected(args.sources, SOURCES)
        scrape_args = ScrapeArguments(sources, session, output)

        match Mode(args.mode):
            case Mode.INDIVIDUAL:
                _scrape_individual(scrape_args)
            case Mode.COMBINED:
                _scrape_combined(scrape_args)


if __name__ == "__main__":
    main()

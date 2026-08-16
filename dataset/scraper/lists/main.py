from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from enum import StrEnum
from functools import reduce
from pathlib import Path
from typing import Iterator, cast

import requests

from common import LoggerConfig, setup_root_logger
from scraper.exceptions import HTMLError
from scraper.lists import SOURCES, Source
from scraper.models import (
    ScrapeResult,
    SetsCatalog,
    SourceName,
    combine_source_names,
    merge_catalogs,
    merge_metadata,
    merge_scrape_result,
)

logger = logging.getLogger(__name__)

_ALL = "ALL"


class Mode(StrEnum):
    INDIVIDUAL = "INDIVIDUAL"
    COMBINED = "COMBINED"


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
    sources = sorted(SOURCES.keys())
    modes = sorted(list(Mode))
    log_levels = sorted(
        [logging.getLevelName(l).lower() for l in [logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR]]
    )

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sources",
        type=str,
        nargs="*",
        choices=[_ALL] + sources,
        required=True,
        metavar="SOURCE",
        help=f"Sources to scrape: {_ALL}, {', '.join(sources)} (default: {_ALL})",
    )
    parser.add_argument(
        "--mode",
        type=Mode,
        choices=modes,
        required=True,
        metavar="MODE",
        help="Output layout: 'INDIVIDUAL' writes one file per set; 'COMBINED' merges all sets into a single catalog file",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        metavar="OUTPUT_DIR",
        help="Output directory where fetched list of sets is saved",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        choices=log_levels,
        default="INFO",
        metavar="LOG_LEVEL",
        help=f"Logging level: {', '.join(log_levels)} (default: INFO)",
    )
    return parser.parse_args()


def _selected(names: list[str]) -> list[type[Source]]:
    if _ALL in names:
        return list(SOURCES.values())
    seen: set[str] = set()
    return [SOURCES[name] for name in names if not (name in seen or seen.add(name))]


def main() -> None:
    args = _parse_args()

    output = Path(args.output)
    output.mkdir(exist_ok=True, parents=True)

    logger_config = LoggerConfig(level=str(args.log_level).upper())
    setup_root_logger(logger_config)

    with requests.Session() as session:
        sources = _selected(args.sources)
        scrape_args = ScrapeArguments(sources, session, output)

        match cast(Mode, args.mode):
            case Mode.INDIVIDUAL:
                _scrape_individual(scrape_args)
            case Mode.COMBINED:
                _scrape_combined(scrape_args)


if __name__ == "__main__":
    main()

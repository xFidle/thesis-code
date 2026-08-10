from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from enum import StrEnum
from functools import reduce
from pathlib import Path
from typing import Iterator, cast

import requests

import common  # noqa: F401
from scraper.lists import SOURCES, Source
from scraper.models import SetsCatalog, SourceName, merge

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


def _scrape_individual(args: ScrapeArguments) -> None:
    for source in args.sources:
        try:
            catalog = source().scrape(args.session)
            source.logger.info(f"Scraped {catalog.unique_count} unique sets from {source.URL!r}")
            filepath = args.output_dir / f"{source.NAME.lower()}.json"
            catalog.save(filepath)
            source.logger.info(f"Saved results to {filepath}")
        except Exception as e:
            source.logger.error(f"Failed to extract sets from {source.URL!r}: {e}")


def _scrape_combined(args: ScrapeArguments) -> None:
    # Skipp STONE_WARS as it is considered as refrenece
    sources = [s for s in args.sources if s.NAME != SourceName.STONE_WARS]
    catalogs: list[SetsCatalog] = []
    for source in sources:
        try:
            catalog = source().scrape(args.session)
            source.logger.info(f"Scraped {catalog.unique_count} unique sets from {source.URL!r}")
            catalogs.append(catalog)
        except Exception as e:
            source.logger.error(f"Failed to extract sets from {source.URL!r}: {e}")

    combined = reduce(lambda s1, s2: merge(s1, s2), catalogs, SetsCatalog(0, 0, []))
    logger.info(
        f"Merged sources {' '.join(s.NAME for s in sources)} into one catalog having {combined.unique_count} unique sets"
    )

    filepath = args.output_dir / f"{'_'.join(s.NAME.lower() for s in sources)}.json"
    combined.save(filepath)
    logger.info(f"Saved results to {filepath}")


def _parse_args() -> argparse.Namespace:
    sources = sorted(SOURCES.keys())
    modes = sorted(list(Mode))

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "sources",
        nargs="*",
        choices=[_ALL] + sources,
        metavar="SOURCE",
        help=f"Sources to scrape: {_ALL}, {', '.join(sources)} (default: {_ALL})",
    )
    parser.add_argument(
        "mode",
        choices=modes,
        metavar="MODE",
        help="Output layout: 'INDIVIDUAL' writes one file per set; 'COMBINED' merges all sets into a single catalog file",
    )
    parser.add_argument(
        "--output-dir",
        help="Output directory where fetched list of sets is saved",
    )
    return parser.parse_args()


def _selected(names: list[str]) -> list[type[Source]]:
    if _ALL in names:
        return list(SOURCES.values())
    seen: set[str] = set()
    return [SOURCES[name] for name in names if not (name in seen or seen.add(name))]


def main() -> None:
    args = _parse_args()
    output = Path(args.output_dir)
    output.mkdir(exist_ok=True, parents=True)

    with requests.Session() as session:
        sources = _selected(args.sources)
        scrape_args = ScrapeArguments(sources, session, output)
        mode = cast(Mode, args.mode)
        match mode:
            case Mode.INDIVIDUAL:
                _scrape_individual(scrape_args)
            case Mode.COMBINED:
                _scrape_combined(scrape_args)


if __name__ == "__main__":
    main()

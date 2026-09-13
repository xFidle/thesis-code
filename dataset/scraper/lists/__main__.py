from __future__ import annotations

import argparse
import functools
import logging
import sys
from pathlib import Path

import requests
from fake_useragent import UserAgent

from common.cli_utils import ALL, add_log_level_argument
from common.logger import LoggerConfig, setup_root_logger
from common.runner import Action, run_stage
from scraper.exceptions import HTMLError
from scraper.lists import Source, action, get_source_by_name
from scraper.models import SourceName

logger = logging.getLogger(__name__)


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


def _resolve_sources(args: argparse.Namespace) -> list[Source]:
    names = [*SourceName] if ALL in args.sources else [SourceName(name) for name in args.sources]
    return [get_source_by_name(name)() for name in names]


def _resolve_action(args: argparse.Namespace, session: requests.Session) -> Action[Source]:
    return functools.partial(action.scrape, session, args.output)


def main() -> int:
    """
    Console entry point of the 'lists' stage, which produces the '<source>.json' catalogs every later stage reads.
    Owns process-wide setup (logging, output directory, shared HTTP session) so the scrapers stay free of it.
    """
    args = _parse_args()
    setup_root_logger(LoggerConfig(level=args.log_level))
    args.output.mkdir(exist_ok=True, parents=True)

    with requests.Session() as session:
        ua = UserAgent()
        session.headers["User-Agent"] = str(ua.chrome)

        return run_stage(
            _resolve_sources(args),
            _resolve_action(args, session),
            errors=(HTMLError, requests.RequestException),
            label="Scraping",
        )


if __name__ == "__main__":
    sys.exit(main())

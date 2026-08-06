from __future__ import annotations

import argparse
from pathlib import Path

import requests

import common  # noqa: F401
from scraper.lists import SOURCES, Source

_ALL = "ALL"


def _parse_args() -> argparse.Namespace:
    sources = sorted(SOURCES.keys())
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "sources",
        nargs="*",
        choices=[_ALL] + sources,
        metavar="SOURCE",
        help=f"Sources to scrape: {_ALL}, {', '.join(sources)} (default: {_ALL})",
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


# TODO: add argument as all sets combined into one
def main() -> None:
    args = _parse_args()
    with requests.Session() as session:
        for source in _selected(args.sources):
            try:
                catalog = source().scrape(session)
                source.logger.info(f"Scraped {catalog.unique_count} unique sets from {source.URL!r}")

                filepath = Path(args.output_dir) / f"{source.NAME.lower()}.json"
                catalog.save(filepath)
                source.logger.info(f"Saved results to {filepath}")

            except Exception as e:
                source.logger.error(f"Failed to extract sets from {source.URL!r}: {e}")


if __name__ == "__main__":
    main()

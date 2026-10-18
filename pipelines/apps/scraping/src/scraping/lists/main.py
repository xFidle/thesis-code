from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import Annotated, cast

import requests
import typer
from fake_useragent import UserAgent

from common.logger import LoggerConfig, setup_root_logger
from common.progress import rich_progress_bar
from common.runner import Action, run_stage
from scraping.exceptions import HTMLError
from scraping.lists import action
from scraping.lists.source import Source, get_source_by_name
from scraping.models import SourceName

logger = logging.getLogger(__name__)


def _resolve_sources_names(values: list[str]) -> list[SourceName]:
    return [*SourceName] if "all" in values else [SourceName(v.upper()) for v in values]


def _resolve_sources(sources: list[SourceName]) -> list[Source]:
    return [get_source_by_name(source)() for source in sources]


def _resolve_action(output_dir: Path, session: requests.Session) -> Action[Source]:
    return functools.partial(action.scrape, session, output_dir)


app = typer.Typer(name="Lists", help="Scrape the lists of sets published by the supported sources.")

Sources = Annotated[
    list[str],
    typer.Option(
        "--sources",
        "-s",
        help="Sources names that should be scraped from the web",
        callback=_resolve_sources_names,
        metavar="<source_name|all>",
        case_sensitive=False,
    ),
]
OutputDir = Annotated[
    Path,
    typer.Option(
        "--output-dir",
        "-o",
        help="Output directory where fetched lists of sets are saved",
        dir_okay=True,
        file_okay=False,
    ),
]
LogLevel = Annotated[
    str,
    typer.Option(
        "--log-level",
        "-ll",
        help="Logging level",
        metavar="<log-level>",
    ),
]


@app.command(help="Scrape web to retrieve desired sets lists")
def scrape(sources: Sources, output_dir: OutputDir, log_level: LogLevel = "INFO") -> int:
    setup_root_logger(LoggerConfig(level=log_level))
    output_dir.mkdir(exist_ok=True, parents=True)

    with requests.Session() as session:
        ua = UserAgent()
        session.headers["User-Agent"] = str(ua.chrome)
        with rich_progress_bar() as progress:
            raise typer.Exit(
                run_stage(
                    _resolve_sources(cast(list[SourceName], sources)),
                    _resolve_action(output_dir, session),
                    errors=[HTMLError, requests.RequestException],
                    label="SCRAPING",
                    progress=progress,
                )
            )


def main() -> None:
    app()


if __name__ == "__main__":
    main()

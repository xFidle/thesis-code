from __future__ import annotations

import functools
import logging
from enum import StrEnum
from pathlib import Path
from typing import Annotated, cast

import typer

from common.logger import LoggerConfig, setup_root_logger
from common.runner import Action, run_stage
from scraping.comparison import action
from scraping.models import SetsCatalog, SourceName

logger = logging.getLogger(__name__)


class Mode(StrEnum):
    INDIVIDUAL = "INDIVIDUAL"
    COMBINED = "COMBINED"


def _resolve_candidates(reference: SourceName, candidates: list[str]) -> list[SourceName]:
    cans = [*SourceName] if "all" in candidates else [SourceName(c.upper()) for c in candidates]
    return [c for c in cans if c != reference]


def _resolve_catalogs(mode: Mode, lists_dir: Path, candidates: list[SourceName]) -> list[SetsCatalog]:
    catalogs = [SetsCatalog.load(lists_dir / candidate.catalog_filename) for candidate in candidates]
    match Mode(mode):
        case Mode.INDIVIDUAL:
            return catalogs
        case Mode.COMBINED:
            return [sum(catalogs, SetsCatalog.default())]


def _resolve_action(output_dir: Path, reference: SetsCatalog) -> Action[SetsCatalog]:
    output_dir.mkdir(exist_ok=True, parents=True)
    return functools.partial(action.compare, reference, output_dir)


def _run(
    mode: Mode,
    reference: SourceName,
    candidates: list[SourceName],
    lists_dir: Path,
    output_dir: Path,
    log_level: str,
) -> None:
    setup_root_logger(LoggerConfig(level=log_level))
    try:
        ref = SetsCatalog.load(lists_dir / SourceName(reference).catalog_filename)
        catalogs = _resolve_catalogs(mode, lists_dir, candidates)
    except FileNotFoundError as e:
        logger.error(
            f"No scraped list at {e.filename}. Download the lists first using 'uv run lists --sources {e.filename}'"
        )
        raise typer.Exit(1) from e

    raise typer.Exit(
        run_stage(
            catalogs,
            _resolve_action(output_dir, ref),
            errors=[OSError],
            label="COMPARING",
            describe=lambda catalog: catalog.name,
        )
    )


app = typer.Typer(name="Compare", help="Compare the scraped lists of sets against the reference list.")

Reference = Annotated[
    SourceName,
    typer.Option(
        "--reference",
        "-r",
        help="Source the others are compared against",
        metavar="<source_name>",
        case_sensitive=False,
    ),
]
Candidates = Annotated[
    list[str],
    typer.Option(
        "--candidates",
        "-c",
        help="Sources checked against the reference",
        callback=_resolve_candidates,
        metavar="<source_name>",
        case_sensitive=False,
    ),
]
ListsDir = Annotated[
    Path,
    typer.Option(
        "--lists-dir",
        "-l",
        help="Directory holding the scraped lists",
        exists=True,
        dir_okay=True,
        file_okay=False,
    ),
]
OutputDir = Annotated[
    Path,
    typer.Option(
        "--output-dir",
        "-o",
        help="Directory to write the comparision report to",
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


@app.command(help="Compare one candidate list at a time")
def individual(
    candidates: Candidates,
    lists_dir: ListsDir,
    output_dir: OutputDir,
    reference: Reference = SourceName.STONE_WARS,
    log_level: LogLevel = "INFO",
) -> None:
    _run(Mode.INDIVIDUAL, reference, cast(list[SourceName], candidates), lists_dir, output_dir, log_level)


@app.command(help="Compare a single list merged from all the candidates")
def combined(
    candidates: Candidates,
    lists_dir: ListsDir,
    output_dir: OutputDir,
    reference: Reference = SourceName.STONE_WARS,
    log_level: LogLevel = "INFO",
) -> None:
    _run(Mode.COMBINED, reference, cast(list[SourceName], candidates), lists_dir, output_dir, log_level)


def main() -> None:
    app()


if __name__ == "__main__":
    main()

from __future__ import annotations

import asyncio
import functools
import logging
from pathlib import Path
from typing import Annotated, cast

import typer

from common.logger import LoggerConfig, scoped_logger, setup_root_logger
from common.progress import StageProgress, rich_progress_bar
from common.runner import AsyncAction, run_stage_async
from scraping.download import action
from scraping.download.downloader import Downloader, get_downloader_by_name, registered_downloaders
from scraping.download.exceptions import DownloadError
from scraping.models import SetsCatalog, SourceName

logger = logging.getLogger(__name__)

_DOWNLOADABLE = [name for name in SourceName if name != SourceName.STONE_WARS]


def _resolve_downloaders_names(values: list[str]) -> list[SourceName]:
    return registered_downloaders() if "all" in values else [SourceName(c.upper()) for c in values]


def _resolve_downloaders(names: list[SourceName], lists_dir: Path, progress: StageProgress | None) -> list[Downloader]:
    return [
        get_downloader_by_name(name)(SetsCatalog.load(lists_dir / name.catalog_filename), progress) for name in names
    ]


def _resolve_action(reference: SetsCatalog, output_dir: Path, dry_run: bool) -> AsyncAction[Downloader]:
    if dry_run:
        return functools.partial(action.dry_run, reference, set[str]())
    output_dir.mkdir(exist_ok=True, parents=True)
    return functools.partial(action.download, reference, output_dir)


async def _run(
    reference: SourceName, downloaders: list[SourceName], lists_dir: Path, output_dir: Path, dry_run: bool
) -> int:
    try:
        ref = SetsCatalog.load(lists_dir / SourceName(reference).catalog_filename)
    except FileNotFoundError as e:
        logger.error(
            f"No scraped list at {e.filename}. Download the lists first using 'uv run lists --sources {e.filename}'"
        )
        return 1

    with rich_progress_bar() as progress:
        return await run_stage_async(
            _resolve_downloaders(downloaders, lists_dir, progress),
            _resolve_action(ref, output_dir, dry_run),
            errors=[DownloadError],
            label="DOWNLOADING",
            describe=lambda downloader: str(downloader.NAME),
            progress=progress,
        )


app = typer.Typer(
    name="Download",
    help=(
        "Download the models of the sets held by the reference source. "
        "Sources are tried in the order they are given, and a set already "
        "present in the output directory is never fetched twice."
    ),
)


Reference = Annotated[
    SourceName,
    typer.Option(
        "--reference",
        "-r",
        help="Source whose sets decide what gets downloaded",
        metavar="<source_name>",
        case_sensitive=False,
    ),
]
Downloaders = Annotated[
    list[str],
    typer.Option(
        "--downloaders",
        "-d",
        help="Sources to download the models from, first one is the most preferred",
        callback=_resolve_downloaders_names,
        metavar="<source_name|all>",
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
        help="Directory where downloaded 3d models are saved",
        dir_okay=True,
        file_okay=False,
    ),
]
DryRun = Annotated[
    bool,
    typer.Option(
        "--dry-run",
        "-dr",
        help="Run in 'dry-run' mode, only resolve what could be downloaded, but do not perform action",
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


@app.command(help="Download desired catalogs from web using batches")
def download(
    downloaders: Downloaders,
    lists_dir: ListsDir,
    output_dir: OutputDir,
    reference: Reference = SourceName.STONE_WARS,
    log_level: LogLevel = "INFO",
    dry_run: DryRun = False,
) -> None:
    setup_root_logger(LoggerConfig(level=log_level))
    args = reference, cast(list[SourceName], downloaders), lists_dir, output_dir, dry_run
    if dry_run:
        with scoped_logger(logger, "DRY-RUN"):
            raise typer.Exit(asyncio.run(_run(*args)))
    raise typer.Exit(asyncio.run(_run(*args)))


def main() -> None:
    app()


if __name__ == "__main__":
    main()

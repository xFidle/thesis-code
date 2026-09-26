from __future__ import annotations

import functools
import logging
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from common.logger import LoggerConfig, LogQueue, setup_root_logger, setup_worker_logger
from common.progress import rich_progress_bar
from common.runner import DEFAULT_JOBS, Action, run_stage, run_stage_parallel
from renderer.blender_runtime_utils import blender_version
from renderer.downgrade import action
from renderer.exceptions import BlenderError

logger = logging.getLogger(__name__)


class Mode(StrEnum):
    SINGLE = "SINGLE"
    ALL = "ALL"


def _resolve_files(mode: Mode, source: Path) -> list[Path]:
    match Mode(mode):
        case Mode.SINGLE:
            return [source]
        case Mode.ALL:
            return sorted(f for f in source.glob("*.blend") if f.is_file())


def _resolve_action(blender: Path, version: str, output_dir: Path, overwrite: bool) -> Action[Path]:
    output_dir.mkdir(exist_ok=True, parents=True)
    return functools.partial(action.downgrade, blender, version, output_dir=output_dir, overwrite=overwrite)


def _setup_worker(queue: LogQueue, log_level: str) -> None:
    setup_worker_logger(queue, LoggerConfig(level=log_level))


def _run(
    mode: Mode,
    source: Path,
    blender: Path,
    output_dir: Path,
    overwrite: bool,
    jobs: int,
    log_level: str,
) -> None:
    setup_root_logger(LoggerConfig(level=log_level))
    try:
        version = blender_version(blender)
    except BlenderError as e:
        logger.error(f"Could not resolve the version to downgrade to: {e}")
        raise typer.Exit(1) from e

    files = _resolve_files(mode, source)
    action_to_run = _resolve_action(blender, version, output_dir, overwrite)
    if mode == Mode.SINGLE or jobs == 1:
        raise typer.Exit(
            run_stage(
                files,
                action_to_run,
                errors=[BlenderError],
                label="Downgrade",
                describe=lambda file: file.stem,
            )
        )

    with rich_progress_bar() as progress:
        raise typer.Exit(
            run_stage_parallel(
                files,
                action_to_run,
                errors=[BlenderError],
                label="DOWNGRADING",
                describe=lambda file: file.stem,
                progress=progress,
                jobs=max(1, min(jobs, len(files))),
                initializer=_setup_worker,
                initargs=(log_level,),
            )
        )


app = typer.Typer(
    name="downgrade",
    help="Resave standardized models with an older Blender, into a directory named after its version.",
)

ModelFile = Annotated[
    Path,
    typer.Argument(
        help="Path to the .blend file to resave",
        metavar="<model_file>",
        exists=True,
        dir_okay=False,
        file_okay=True,
    ),
]
ModelsDir = Annotated[
    Path,
    typer.Argument(
        help="Directory holding the .blend files to resave",
        metavar="<models_dir>",
        exists=True,
        dir_okay=True,
        file_okay=False,
    ),
]
Blender = Annotated[
    Path,
    typer.Option(
        "--blender",
        "-b",
        help="Blender to resave with, either its executable or the directory holding it",
        metavar="<blender>",
        exists=True,
    ),
]
OutputDir = Annotated[
    Path,
    typer.Option(
        "--output-dir",
        "-o",
        help="Output directory where the resaved models are saved, created if missing",
        dir_okay=True,
        file_okay=False,
    ),
]
Overwrite = Annotated[
    bool,
    typer.Option(
        "--overwrite",
        "-ow",
        help="Resave file even if output already exists",
        metavar="<flag>",
    ),
]
Jobs = Annotated[
    int,
    typer.Option(
        "--jobs",
        "-j",
        help="Worker processes to resave with, each running its own Blender",
        min=1,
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


@app.command(help="Resave a single model")
def single(
    model: ModelFile,
    blender: Blender,
    output_dir: OutputDir,
    overwrite: Overwrite = False,
    log_level: LogLevel = "INFO",
) -> None:
    _run(Mode.SINGLE, model, blender, output_dir, overwrite, 1, log_level)


@app.command(name="all", help="Resave every model in a directory")
def every(
    models: ModelsDir,
    blender: Blender,
    output_dir: OutputDir,
    overwrite: Overwrite = False,
    jobs: Jobs = DEFAULT_JOBS,
    log_level: LogLevel = "INFO",
) -> None:
    _run(Mode.ALL, models, blender, output_dir, overwrite, jobs, log_level)


def main() -> None:
    app()


if __name__ == "__main__":
    main()

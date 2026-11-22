from __future__ import annotations

import functools
import logging
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from blender_utils.exceptions import BlenderError
from blender_utils.runtime import path_without_bpy
from common.logger import LoggerConfig, LogQueue, setup_root_logger, setup_worker_logger
from common.progress import rich_progress_bar
from common.runner import DEFAULT_JOBS, Action, run_stage, run_stage_parallel
from preprocessing import action
from preprocessing.config import SharedConfig

logger = logging.getLogger(__name__)


class Mode(StrEnum):
    SINGLE = "SINGLE"
    ALL = "ALL"


def _resolve_files(mode: Mode, source: Path) -> list[Path]:
    match Mode(mode):
        case Mode.SINGLE:
            return [source]
        case Mode.ALL:
            return [f for f in source.iterdir() if f.is_file()]


def _resolve_action(
    config: Path, output_dir: Path, dry_run: bool, skip_suspicious: bool, overwrite: bool, keep_orientation: bool
) -> Action[Path]:
    cfg = SharedConfig.load(config)
    flags = action.StandardizeFlags(skip_suspicious, overwrite, keep_orientation)
    if dry_run:
        return functools.partial(action.dry_run, cfg, flags)
    output_dir.mkdir(exist_ok=True, parents=True)
    return functools.partial(action.standardize, cfg, flags, output_dir=output_dir)


def _setup_worker(queue: LogQueue, log_level: str) -> None:
    setup_worker_logger(queue, LoggerConfig(level=log_level))


def _run(
    mode: Mode,
    source: Path,
    config: Path,
    output_dir: Path,
    dry_run: bool,
    skip_suspicious: bool,
    overwrite: bool,
    keep_orientation: bool,
    jobs: int,
    log_level: str,
) -> None:
    setup_root_logger(LoggerConfig(level=log_level))

    files = _resolve_files(mode, source)
    action_to_run = _resolve_action(config, output_dir, dry_run, skip_suspicious, overwrite, keep_orientation)
    if mode == Mode.SINGLE or jobs == 1:
        raise typer.Exit(
            run_stage(
                files,
                action_to_run,
                errors=[BlenderError],
                label="Standardization",
                describe=lambda file: file.stem,
            )
        )

    with path_without_bpy(), rich_progress_bar() as progress:
        raise typer.Exit(
            run_stage_parallel(
                files,
                action_to_run,
                errors=[BlenderError],
                label="STANDARDIZING",
                describe=lambda file: file.stem,
                progress=progress,
                jobs=max(1, min(jobs, len(files))),
                initializer=_setup_worker,
                initargs=(log_level,),
            )
        )


app = typer.Typer(
    name="Standardize",
    help="Standardize raw models - drop loose parts, save each comparable build on its own, centered and resized to same bounding box.",
)

ModelFile = Annotated[
    Path,
    typer.Argument(
        help="Path to the model to standardize",
        metavar="<model_file>",
        exists=True,
        dir_okay=False,
        file_okay=True,
    ),
]
ModelsDir = Annotated[
    Path,
    typer.Argument(
        help="Directory holding raw models in different formats (.ldr, .mpd, .l3b, .lxf, .zmbx)",
        metavar="<models_dir>",
        exists=True,
        dir_okay=True,
        file_okay=False,
    ),
]
Config = Annotated[
    Path,
    typer.Option(
        "--config",
        "-c",
        help="File holding the .toml config for standardization",
        exists=True,
        dir_okay=False,
        file_okay=True,
    ),
]
OutputDir = Annotated[
    Path,
    typer.Option(
        "--output-dir",
        "-o",
        help="Output directory where the processed models are saved, created if missing",
        dir_okay=True,
        file_okay=False,
    ),
]
DryRun = Annotated[
    bool,
    typer.Option(
        "--dry-run",
        "-dr",
        help="Report what standardization would do without writing any .blend file",
        metavar="<flag>",
    ),
]
SkipSuspicious = Annotated[
    bool,
    typer.Option(
        "--skip-suspicious",
        "-ss",
        help="Do not process sets marked as suspicious",
        metavar="<flag>",
    ),
]
Overwrite = Annotated[
    bool,
    typer.Option(
        "--overwrite",
        "-ow",
        help="Process file even if output already exists",
        metavar="<flag>",
    ),
]
KeepOrientation = Annotated[
    bool,
    typer.Option(
        "--keep-orientation",
        "-ko",
        help="Keep the orientation from the loaded model definition, skip rotation based on stud direction",
        metavar="<flag>",
    ),
]
Jobs = Annotated[
    int,
    typer.Option(
        "--jobs",
        "-j",
        help="Worker processes to standardize with, each running its own Blender",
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


@app.command(help="Standardize a single model")
def single(
    model: ModelFile,
    config: Config,
    output_dir: OutputDir,
    dry_run: DryRun = False,
    skip_suspicious: SkipSuspicious = False,
    overwrite: Overwrite = False,
    keep_orientation: KeepOrientation = False,
    log_level: LogLevel = "INFO",
) -> None:
    _run(Mode.SINGLE, model, config, output_dir, dry_run, skip_suspicious, overwrite, keep_orientation, 1, log_level)


@app.command(name="all", help="Standardize every model in a directory")
def every(
    models: ModelsDir,
    config: Config,
    output_dir: OutputDir,
    dry_run: DryRun = False,
    skip_suspicious: SkipSuspicious = False,
    overwrite: Overwrite = False,
    keep_orientation: KeepOrientation = False,
    jobs: Jobs = DEFAULT_JOBS,
    log_level: LogLevel = "INFO",
) -> None:
    _run(Mode.ALL, models, config, output_dir, dry_run, skip_suspicious, overwrite, keep_orientation, jobs, log_level)


def main() -> None:
    app()


if __name__ == "__main__":
    main()

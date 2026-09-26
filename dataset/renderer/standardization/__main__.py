import argparse
import functools
import logging
import sys
from enum import StrEnum
from pathlib import Path

from dotenv import load_dotenv

from common import LoggerConfig, setup_root_logger
from common.cli_utils import add_log_level_argument, exisiting_file, existing_directory
from common.logger import LogQueue, setup_worker_logger
from common.runner import Action, default_jobs, run_stage, run_stage_parallel
from renderer.blender_runtime_utils import path_without_bpy
from renderer.exceptions import BlenderError
from renderer.standardization import action
from renderer.standardization.config import SharedConfig

logger = logging.getLogger(__name__)


class Mode(StrEnum):
    SINGLE = "SINGLE"
    ALL = "ALL"


def _shared_options() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "config",
        type=exisiting_file,
        metavar="CONFIG_FILE",
        help="File holding the .toml config for standardization",
    )

    destination = shared.add_mutually_exclusive_group(required=True)
    destination.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what standardization would do without writing any .blend file",
    )
    destination.add_argument(
        "--output",
        type=Path,
        metavar="OUTPUT_DIR",
        help="Output directory where the processed models are saved, created if missing",
    )

    shared.add_argument(
        "--skip-suspicious",
        action="store_true",
        help="Do not process sets marked as suspicious",
    )
    shared.add_argument(
        "--overwrite",
        action="store_true",
        help="Process file even if output already exists",
    )
    add_log_level_argument(shared)

    return shared


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="standardize",
        description="Standardize raw models - keep only the biggest submodel, center and resize to same bounding box",
    )
    modes = parser.add_subparsers(dest="mode", required=True, metavar="MODE")
    shared = _shared_options()

    single = modes.add_parser(Mode.SINGLE, parents=[shared], help="Standardize a single model")
    single.add_argument(
        "model",
        type=exisiting_file,
        metavar="MODEL_FILE",
        help="Path to the model to standardize",
    )

    every = modes.add_parser(Mode.ALL, parents=[shared], help="Standardize every model in a directory")
    every.add_argument(
        "models",
        type=existing_directory,
        metavar="MODELS_DIR",
        help="Directory holding raw models in different formats (.ldr, .mpd, .l3b, .lxf, .zmbx)",
    )
    every.add_argument(
        "--jobs",
        type=int,
        default=default_jobs(),
        metavar="N",
        help=f"Worker processes to standardize with, each running its own Blender (default: {default_jobs()})",
    )

    return parser.parse_args()


def _resolve_files(args: argparse.Namespace) -> list[Path]:
    match Mode(args.mode):
        case Mode.SINGLE:
            return [args.model]
        case Mode.ALL:
            return [f for f in Path(args.models).iterdir() if f.is_file()]


def _resolve_action(args: argparse.Namespace) -> Action[Path]:
    cfg = SharedConfig.from_toml(args.config)
    if args.dry_run:
        return functools.partial(action.dry_run, cfg)
    args.output.mkdir(exist_ok=True, parents=True)
    flags = action.StandardizeFlags(args.skip_suspicious, args.overwrite)
    return functools.partial(action.standardize, cfg, flags, output_dir=args.output)


def _setup_worker(queue: LogQueue, log_level: str) -> None:
    load_dotenv()
    setup_worker_logger(queue, LoggerConfig(level=log_level))


def main() -> int:
    args = _parse_args()
    load_dotenv()
    setup_root_logger(LoggerConfig(level=args.log_level))

    files, action_to_run = _resolve_files(args), _resolve_action(args)
    if Mode(args.mode) == Mode.SINGLE or args.jobs == 1:
        return run_stage(
            files,
            action_to_run,
            errors=[BlenderError],
            label="Standardization",
            describe=lambda file: file.stem,
        )

    with path_without_bpy():
        return run_stage_parallel(
            files,
            action_to_run,
            errors=[BlenderError],
            label="Standardization",
            describe=lambda file: file.stem,
            use_progress=True,
            jobs=min(args.jobs, len(files)),
            initializer=_setup_worker,
            initargs=(args.log_level,),
        )


if __name__ == "__main__":
    sys.exit(main())

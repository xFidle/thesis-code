import argparse
import functools
import logging
import sys
from enum import StrEnum
from pathlib import Path

from common import LoggerConfig, setup_root_logger
from common.cli_utils import add_log_level_argument, exisiting_file, existing_directory
from common.logger import LogQueue, setup_worker_logger
from common.runner import Action, default_jobs, run_stage, run_stage_parallel
from renderer.blender_runtime_utils import blender_version
from renderer.downgrade import action
from renderer.exceptions import BlenderError

logger = logging.getLogger(__name__)


class Mode(StrEnum):
    SINGLE = "SINGLE"
    ALL = "ALL"


def _shared_options() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--blender",
        type=Path,
        required=True,
        metavar="BLENDER",
        help="Blender to resave with, either its executable or the directory holding it",
    )
    shared.add_argument(
        "--output",
        type=Path,
        required=True,
        metavar="OUTPUT_DIR",
        help="Output directory where the resaved models are saved, created if missing",
    )
    shared.add_argument(
        "--overwrite",
        action="store_true",
        help="Resave file even if output already exists",
    )
    add_log_level_argument(shared)

    return shared


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="downgrade",
        description="Resave standardized models with an older Blender, into a directory named after its version",
    )
    modes = parser.add_subparsers(dest="mode", required=True, metavar="MODE")
    shared = _shared_options()

    single = modes.add_parser(Mode.SINGLE, parents=[shared], help="Resave a single model")
    single.add_argument(
        "model",
        type=exisiting_file,
        metavar="MODEL_FILE",
        help="Path to the .blend file to resave",
    )

    every = modes.add_parser(Mode.ALL, parents=[shared], help="Resave every model in a directory")
    every.add_argument(
        "models",
        type=existing_directory,
        metavar="MODELS_DIR",
        help="Directory holding the .blend files to resave",
    )
    every.add_argument(
        "--jobs",
        type=int,
        default=default_jobs(),
        metavar="N",
        help=f"Worker processes to resave with, each running its own Blender (default: {default_jobs()})",
    )

    return parser.parse_args()


def _resolve_files(args: argparse.Namespace) -> list[Path]:
    match Mode(args.mode):
        case Mode.SINGLE:
            return [args.model]
        case Mode.ALL:
            return sorted(f for f in Path(args.models).glob("*.blend") if f.is_file())


def _resolve_action(args: argparse.Namespace, version: str) -> Action[Path]:
    args.output.mkdir(exist_ok=True, parents=True)
    flags = action.DowngradeFlags(args.overwrite)
    return functools.partial(action.downgrade, flags, args.blender, version, output_dir=args.output)


def _setup_worker(queue: LogQueue, log_level: str) -> None:
    setup_worker_logger(queue, LoggerConfig(level=log_level))


def main() -> int:
    args = _parse_args()
    setup_root_logger(LoggerConfig(level=args.log_level))

    try:
        version = blender_version(args.blender)
    except BlenderError as e:
        logger.error(f"Could not resolve the version to downgrade to: {e}")
        return 1

    files, action_to_run = _resolve_files(args), _resolve_action(args, version)
    if Mode(args.mode) == Mode.SINGLE or args.jobs == 1:
        return run_stage(
            files,
            action_to_run,
            errors=[BlenderError],
            label="Downgrade",
            describe=lambda file: file.stem,
        )

    return run_stage_parallel(
        files,
        action_to_run,
        errors=[BlenderError],
        label="Downgrade",
        describe=lambda file: file.stem,
        use_progress=True,
        jobs=max(1, min(args.jobs, len(files))),
        initializer=_setup_worker,
        initargs=(args.log_level,),
    )


if __name__ == "__main__":
    sys.exit(main())

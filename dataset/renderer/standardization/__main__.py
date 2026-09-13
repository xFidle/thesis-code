import argparse
import functools
import logging
import sys
from enum import StrEnum
from pathlib import Path

from dotenv import load_dotenv

from common import LoggerConfig, setup_root_logger
from common.cli_utils import add_log_level_argument, exisiting_file, existing_directory
from common.runner import Action, run_stage
from renderer.exceptions import BlenderError
from renderer.standardization import action
from renderer.standardization.action import StandardizeConfig

logger = logging.getLogger(__name__)


class Mode(StrEnum):
    SINGLE = "SINGLE"
    ALL = "ALL"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="standardization",
        description="Standardize raw models - keep only the biggest submodel, center and resize to same bounding box",
    )
    parser.add_argument(
        "--models",
        type=existing_directory,
        required=False,
        metavar="MODELS_DIR",
        help=f"Directory holding raw models in different formats (.ldr, .lxf, .zmbx), required in {Mode.ALL}",
    )
    parser.add_argument(
        "--config",
        type=exisiting_file,
        required=False,
        metavar="CONFIG_FILE",
        help="File holding .toml config needed for standardization",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=False,
        metavar="OUTPUT_DIR",
        help="Output directory where processed models are saved, required unless --dry-run",
    )
    parser.add_argument(
        "--mode",
        choices=sorted(Mode),
        required=True,
        metavar="MODE",
        help=f"Input type: {Mode.SINGLE} processes only one model at time while {Mode.ALL} do all of them",
    )
    parser.add_argument(
        "--filename",
        type=exisiting_file,
        required=False,
        metavar="FILE",
        help=f"Path to a single model (required in {Mode.SINGLE})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what standardization would do without writing any .blend file",
    )

    add_log_level_argument(parser)
    args = parser.parse_args()

    if Mode(args.mode) is Mode.SINGLE and args.filename is None:
        parser.error(f"--filename is required in {Mode.SINGLE}")
    if Mode(args.mode) is Mode.ALL and args.models is None:
        parser.error(f"--models is required in {Mode.ALL}")
    if not args.dry_run and args.output is None:
        parser.error("--output is required unless --dry-run is given")

    return args


def _resolve_files(args: argparse.Namespace) -> list[Path]:
    match Mode(args.mode):
        case Mode.SINGLE:
            return [args.filename]
        case Mode.ALL:
            return sorted(f for f in args.models.iterdir() if f.is_file())


def _resolve_action(args: argparse.Namespace) -> Action[Path]:
    cfg = StandardizeConfig.from_toml(args.config) if args.config else StandardizeConfig()
    if args.dry_run:
        return functools.partial(action.dry_run, cfg)
    args.output.mkdir(exist_ok=True, parents=True)
    return functools.partial(action.standardize, cfg, output_dir=args.output)


def main() -> int:
    args = _parse_args()
    load_dotenv()
    setup_root_logger(LoggerConfig(level=args.log_level))

    return run_stage(
        _resolve_files(args),
        _resolve_action(args),
        errors=(BlenderError,),
        label="Standardization",
        describe=lambda file: file.stem,
    )


if __name__ == "__main__":
    sys.exit(main())

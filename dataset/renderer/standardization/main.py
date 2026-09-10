import argparse
import logging
import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from dotenv import load_dotenv

from common import LoggerConfig, setup_root_logger
from common.cli_utils import add_log_level_argument
from common.timer import timed
from renderer.standardization.standardize import standardize

logger = logging.getLogger(__name__)


class Mode(StrEnum):
    SINGLE = "SINGLE"
    ALL = "ALL"


@dataclass(frozen=True)
class StandardizeArguments:
    filenames: list[str]
    models_dir: Path
    output_dir: Path


def _standardize(args: StandardizeArguments) -> int:
    successes, failures = 0, 0
    with timed() as timer:
        for filename in args.filenames:
            path = args.models_dir / filename
            if not path.is_file():
                logger.error(f"{filename!r} does not exist {args.models_dir}")
                failures += 1
                continue

            try:
                standardize(path)

            except Exception as e:
                logger.error(f"Could not process {filename!r}: {e}")
                failures += 1

    logger.info(f"Standardization resutls: successes={successes} failures={failures} in {timer.elapsed:.1f}")
    return 1 if failures > 0 else 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="standardization",
        description="Standardize raw models - keep only the biggest submodel, center and resize to same bounding box",
    )
    parser.add_argument(
        "--models",
        required=True,
        metavar="LISTS_DIR",
        help="Directory holding raw models in different formats (.ldr, .lxf, .zmbx)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        metavar="OUTPUT_DIR",
        help="Output directory where processed models are saved",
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
        metavar="FILE",
        help=f"Model filename (required in {Mode.SINGLE})",
    )

    add_log_level_argument(parser)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    load_dotenv()

    logger_config = LoggerConfig(level=args.log_level)
    setup_root_logger(logger_config)

    output = Path(args.output)
    output.mkdir(exist_ok=True, parents=True)

    models = Path(args.models)

    match Mode(args.mode):
        case Mode.SINGLE:
            args = StandardizeArguments([args.filename], models, output)
            return _standardize(args)
        case Mode.ALL:
            filenames = [f.stem for f in models.iterdir() if f.is_file()]
            args = StandardizeArguments(filenames, models, output)
            return _standardize(args)


if __name__ == "__main__":
    sys.exit(main())

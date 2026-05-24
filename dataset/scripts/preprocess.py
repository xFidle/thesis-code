import bpy

import sys
import argparse
import logging
from pathlib import Path

# Blender runtime is not automatically resolving working dir
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.logger import LoggerConfig, setup_root_logger

MECABRICS_ADDON = "mecabricks lite"

setup_root_logger(LoggerConfig())
logger = logging.getLogger(__name__)


def preprocess(input: Path, output: Path) -> None:
    str_input, str_output = str(input), str(output)
    bpy.ops.preferences.addon_enable(module=MECABRICS_ADDON)
    bpy.ops.import_mecabricks.zmbx(filepath=str_input)  # pyright: ignore
    bpy.ops.wm.save_as_mainfile(filepath=str_output, check_existing=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="Preprocessing script")
    parser.add_argument("input_dir", nargs="?", default="models/zmbx")
    parser.add_argument("output_dir", nargs="?", default="models/blend")
    args = parser.parse_args()
    return args


def main() -> None:
    args = parse_args()
    input_dir, output_dir = Path(args.input_dir), Path(args.output_dir)
    for item in input_dir.iterdir():
        if item.is_file() and item.suffix == ".zmbx":
            new_name = item.with_suffix(".blend").name
            try:
                preprocess(item, output_dir / new_name)
                logger.info("Preprocessed %s -> %s", new_name)
            except Exception as e:
                logger.error("Preprocessing failed for %s: %s", item.name, e)


if __name__ == "__main__":
    main()

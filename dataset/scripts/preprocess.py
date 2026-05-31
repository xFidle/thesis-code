import bpy

import sys
import logging
from mathutils import Vector
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.logger import LoggerConfig, setup_root_logger
from common.config import Config

setup_root_logger(LoggerConfig())
logger = logging.getLogger(__name__)


class ModelNotInSceneException(Exception):
    def __init__(self, model: str) -> None:
        super().__init__(f"Model {model} is not in scene")


def init_blender_env(addons: list[str]) -> None:
    for addon in addons:
        bpy.ops.preferences.addon_enable(module=addon)
        logger.info("Registered addon: %s", addon)


def cleanup_scene() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    logger.info("Removed all objects from scene")


def preprocess(input: Path, output: Path) -> None:
    collection = input.name
    str_input, str_output = str(input), str(output)
    bpy.ops.import_mecabricks.zmbx(filepath=str_input)  # pyright: ignore
    bpy.ops.wm.save_as_mainfile(filepath=str_output, check_existing=False)
    rescale_model(collection)
    center_model(collection)


def center_model(model: str) -> None:
    if model not in bpy.data.collections.keys():
        raise ModelNotInSceneException(model)

    model_objects = bpy.data.collections[model].objects
    if not model_objects:
        return

    z_min = min(obj.location.z for obj in model_objects)
    center = sum((obj.location for obj in model_objects), Vector()) / len(model_objects)
    offset = Vector((-center.x, -center.y, z_min))
    for obj in model_objects:
        obj.location += offset
    logger.info(f"Model {model} moved to scene centre")


def rescale_model(model: str, factor: float = 0.2) -> None:
    if model not in bpy.data.collections.keys():
        raise ModelNotInSceneException(model)

    model_objects = bpy.data.collections[model].objects
    if not model_objects:
        return

    center = sum((obj.location for obj in model_objects), Vector()) / len(model_objects)
    for obj in model_objects:
        obj.location = center + (obj.location - center) * factor
        obj.scale *= factor
    logger.info(f"Model {model} rescaled with factor {factor}")


def main() -> None:
    config = Config.load()
    init_blender_env(config.blender.addons)
    for item in config.preprocess.input_dir.iterdir():
        if item.is_file() and item.suffix == ".zmbx":
            new_name = item.with_suffix(".blend").name
            try:
                cleanup_scene()
                preprocess(item, config.preprocess.output_dir / new_name)
                logger.info(f"Preprocessed {item.name} -> {new_name}")
            except Exception as e:
                logger.error(f"Preprocessing failed for {item.name}: {e}")


if __name__ == "__main__":
    main()

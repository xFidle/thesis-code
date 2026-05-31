import bpy

import sys
import logging
from bpy.types import CollectionObjects, Object
from mathutils import Vector
from pathlib import Path
from dataclasses import dataclass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.logger import LoggerConfig, setup_root_logger
from common.config import Config

setup_root_logger(LoggerConfig())
logger = logging.getLogger(__name__)

PIVOT_KEY = "EMPTY"


class ModelNotFoundException(Exception):
    def __init__(self, model: str) -> None:
        super().__init__(f"Model {model} is not in scene")


class EmptyModelException(Exception):
    def __init__(self, model: str) -> None:
        super().__init__(f"Model {model} is empty")


class MissingPivotException(Exception):
    def __init__(self, model: str) -> None:
        super().__init__(f"Model {model} has no predefined 'Empty' node")


@dataclass
class BoundingBox:
    min: Vector
    max: Vector

    @staticmethod
    def find(collection: CollectionObjects) -> "BoundingBox":
        min_x, min_y, min_z = float("inf"), float("inf"), float("inf")
        max_x, max_y, max_z = float("-inf"), float("-inf"), float("-inf")
        for obj in collection:
            if obj.type != "MESH":
                continue
            for corner in obj.bound_box:  # pyright: ignore
                c = obj.matrix_world @ Vector(corner)
                min_x = min(min_x, c.x)
                min_y = min(min_y, c.y)
                min_z = min(min_z, c.z)
                max_x = max(max_x, c.x)
                max_y = max(max_y, c.y)
                max_z = max(max_z, c.z)

        mn, mx = Vector((min_x, min_y, min_z)), Vector((max_x, max_y, max_z))
        return BoundingBox(min=mn, max=mx)


def init_blender_env(addons: list[str]) -> None:
    for addon in addons:
        bpy.ops.preferences.addon_enable(module=addon)
        logger.info("Registered addon: %s", addon)


def cleanup_scene() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    logger.info("Removed all objects from scene")


def preprocess(input: Path, output: Path) -> None:
    model = input.name
    str_input, str_output = str(input), str(output)
    bpy.ops.import_mecabricks.zmbx(filepath=str_input)  # pyright: ignore

    if model not in bpy.data.collections.keys():
        raise ModelNotFoundException(model)

    collection = bpy.data.collections[model].objects
    if not collection:
        raise EmptyModelException(model)

    pivot = collection.get(PIVOT_KEY)
    if pivot is None:
        raise MissingPivotException(model)

    bpy.context.view_layer.update()
    bbox = BoundingBox.find(collection)

    _normalize_model(pivot, bbox, model)
    _center_model(pivot, model)

    bpy.ops.wm.save_as_mainfile(filepath=str_output, check_existing=False)


def _normalize_model(pivot: Object, bbox: BoundingBox, model: str, target_size: float = 5.0) -> None:
    d = bbox.max - bbox.min
    size = max(d.x, d.y, d.z)
    factor = target_size / size
    center = (bbox.min + bbox.max) / 2
    pivot.location = -center * factor
    pivot.scale *= factor
    logger.info(f"Model {model} rescaled with factor {factor}")


def _center_model(pivot: Object, model: str) -> None:
    pivot.location = Vector((0, 0, 0))
    logger.info(f"Model {model} moved to (0, 0, 0)")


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

# import logging
# import sys
# from dataclasses import dataclass
# from pathlib import Path
#
# import bpy
# from bpy.types import CollectionObjects
# from mathutils import Vector
#
# sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# from common.config import Config
# from common.logger import LoggerConfig, setup_root_logger
#
# setup_root_logger(LoggerConfig())
# logger = logging.getLogger(__name__)
#
# PIVOT_KEY = "Empty"
#
#
# class ModelNotFoundException(Exception):
#     def __init__(self, model: str) -> None:
#         super().__init__(f"Model {model} is not in scene")
#
#
# class EmptyModelException(Exception):
#     def __init__(self, model: str) -> None:
#         super().__init__(f"Model {model} is empty")
#
#
# class MissingPivotException(Exception):
#     def __init__(self, model: str) -> None:
#         super().__init__(f"Model {model} has no predefined 'Empty' node")
#
#
# class ModelNotLoadedException(Exception):
#     def __init__(self, model: str) -> None:
#         super().__init__(f"Model {model} is not loaded to the viewport")
#
#
# @dataclass
# class BoundingBox:
#     min: Vector
#     max: Vector
#
#     @staticmethod
#     def find(collection: CollectionObjects) -> "BoundingBox":
#         min_x, min_y, min_z = float("inf"), float("inf"), float("inf")
#         max_x, max_y, max_z = float("-inf"), float("-inf"), float("-inf")
#         for obj in collection:
#             if obj.type != "MESH":
#                 continue
#             for corner in obj.bound_box:  # pyright: ignore
#                 c = obj.matrix_world @ Vector(corner)
#                 min_x = min(min_x, c.x)
#                 min_y = min(min_y, c.y)
#                 min_z = min(min_z, c.z)
#                 max_x = max(max_x, c.x)
#                 max_y = max(max_y, c.y)
#                 max_z = max(max_z, c.z)
#
#         mn, mx = Vector((min_x, min_y, min_z)), Vector((max_x, max_y, max_z))
#         return BoundingBox(min=mn, max=mx)
#
#
# class LEGOModel:
#     def __init__(self, path: Path, load: bool = True) -> None:
#         self.path = path
#         self.name = path.stem
#         self.is_loaded = False
#         if load:
#             self._load_model()
#
#     def _load_model(self) -> None:
#         bpy.ops.import_mecabricks.zmbx(filepath=str(self.path))  # pyright: ignore
#         if self.name not in bpy.data.collections:
#             raise ModelNotFoundException(self.name)
#
#         collection = bpy.data.collections[self.name].objects
#         if not collection:
#             raise EmptyModelException(self.name)
#
#         pivot = collection.get(PIVOT_KEY)
#         if pivot is None:
#             raise MissingPivotException(self.name)
#
#         bpy.context.view_layer.update()
#         bbox = BoundingBox.find(collection)
#
#         self.is_loaded = True
#         self.collection = collection
#         self.pivot = pivot
#         self.bbox = bbox
#
#     def preprocess(self, output: Path) -> None:
#         if not self.is_loaded:
#             raise ModelNotLoadedException(self.name)
#
#         self._normalize_model()
#         self._center_model()
#         self._save_model(output)
#
#     def _normalize_model(self, target_size=10.0) -> None:
#         d = self.bbox.max - self.bbox.min
#         size = max(d.x, d.y, d.z)
#         factor = target_size / size
#         center = (self.bbox.min + self.bbox.max) / 2
#         self.pivot.location = -center * factor
#         self.pivot.scale *= factor
#         logger.info(f"Model {self.name} rescaled with factor {factor:.4f}")
#
#     def _center_model(self) -> None:
#         centre = Vector((0, 0, 0))
#         self.pivot.location = Vector((0, 0, 0))
#         logger.info(f"Model {self.name} moved to {centre}")
#
#     def _save_model(self, output: Path) -> None:
#         bpy.ops.wm.save_as_mainfile(filepath=str(output), check_existing=True)
#         logger.info(f"Model {self.name} saved to file: {output}")
#
#     def destroy(self) -> None:
#         for obj in list(bpy.data.objects):
#             bpy.data.objects.remove(obj, do_unlink=True)
#         self.is_loaded = False
#         logger.info(f"Removed {self.name} from scene")
#
#
# def init_blender_env(addons: list[str]) -> None:
#     for addon in addons:
#         bpy.ops.preferences.addon_enable(module=addon)
#         logger.info("Registered addon: %s", addon)
#
#
# def main() -> None:
#     config = Config.load()
#     init_blender_env(config.blender.addons)
#     for item in config.preprocess.input_dir.iterdir():
#         if item.is_file() and item.suffix == ".zmbx":
#             new_name = item.with_suffix(".blend").name
#             output = config.preprocess.output_dir / new_name
#             try:
#                 if output.exists():
#                     logger.warning(f"Model {item.stem} already processed, {output.name} exists")
#                     continue
#                 model = LEGOModel(item, load=True)
#                 model.preprocess(output)
#                 model.destroy()
#             except RuntimeError as e:
#                 logger.error(f"Preprocessing failed for {item.name}: {e}")
#
#
# if __name__ == "__main__":
#     main()

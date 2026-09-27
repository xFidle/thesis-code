import logging
from pathlib import Path
from typing import ClassVar, override

from common.streams import silence

with silence():
    import bpy

from renderer import blender_scene_utils
from renderer.blender_runtime_utils import capture_blender_extension_logging
from renderer.standardization.loader import BlenderLoader, FileExtension

logger = logging.getLogger(__name__)


class ZMBXLoader(BlenderLoader):
    """Loads Mecabricks files through the Mecabricks Lite Blender addon."""

    ADDON: ClassVar[str] = "mecabricks lite"
    EXTENSIONS: ClassVar[list[FileExtension]] = [FileExtension.ZMBX]

    @override
    @capture_blender_extension_logging(regex=r"(?i)\b(DEBUG|INFO|WARN|ERROR)\b\s*:?\s*(.*)", dest_logger=logger)
    def load_model_to_scene(self, filename: Path) -> None:
        blender_scene_utils.register_blender_addon(self.ADDON)
        bpy.ops.import_mecabricks.zmbx(filepath=str(filename))  # pyright: ignore

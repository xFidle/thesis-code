import logging
from pathlib import Path
from typing import ClassVar

from typing_extensions import override

from common.logger import capture_stream_logging
from common.streams import silence

with silence():
    import bpy

from preprocessing import blender_scene_utils
from preprocessing.standardization.loader import BlenderLoader, FileExtension

logger = logging.getLogger(__name__)


class ZMBXLoader(BlenderLoader):
    """Loads Mecabricks files through the Mecabricks Lite Blender addon."""

    ADDON: ClassVar[str] = "mecabricks lite"
    EXTENSIONS: ClassVar[list[FileExtension]] = [FileExtension.ZMBX]
    UP_AXIS: ClassVar[tuple[float, float, float]] = (0.0, 1.0, 0.0)

    @override
    @capture_stream_logging(dest_logger=logger, regex=r"(?i)\b(DEBUG|INFO|WARN|ERROR)\b\s*:?\s*(.*)", scope="BLENDER")
    def load_model_to_scene(self, filename: Path) -> None:
        blender_scene_utils.register_blender_addon(self.ADDON)
        bpy.ops.import_mecabricks.zmbx(filepath=str(filename))  # pyright: ignore

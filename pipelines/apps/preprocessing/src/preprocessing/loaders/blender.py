import logging
from pathlib import Path
from typing import ClassVar

from typing_extensions import override

from common.logger import capture_stream_logging
from common.streams import silence
from preprocessing.loader import FileExtension, Loader

with silence():
    import bpy

logger = logging.getLogger(__name__)


class BlenderLoader(Loader, register=True):
    """Loads raw blender files."""

    EXTENSIONS: ClassVar[list[FileExtension]] = [FileExtension.BLEND]
    UP_AXIS: ClassVar[tuple[float, float, float]] = (0.0, 1.0, 0.0)

    @override
    @capture_stream_logging(dest_logger=logger, scope="BLENDER")
    def load_model_to_scene(self, filename: Path) -> None:
        bpy.ops.wm.open_mainfile(filepath=str(filename))

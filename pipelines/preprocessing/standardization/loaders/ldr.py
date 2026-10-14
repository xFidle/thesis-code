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


class LDRLoader(BlenderLoader, register=True):
    """Loads LDraw-family files through the ImportLDraw Blender addon."""

    ADDON: ClassVar[str] = "io_scene_importldraw"
    EXTENSIONS: ClassVar[list[FileExtension]] = [FileExtension.LDR, FileExtension.MPD, FileExtension.L3B]
    UP_AXIS: ClassVar[tuple[float, float, float]] = (0.0, -1.0, 0.0)

    @override
    @capture_stream_logging(dest_logger=logger, regex=r".*\]\s+(.*)", scope="BLENDER")
    def load_model_to_scene(self, filename: Path) -> None:
        blender_scene_utils.register_blender_addon(self.ADDON)
        bpy.ops.import_scene.importldraw(  # pyright: ignore
            filepath=str(filename),
            ldrawPath=self.cfg.tools_config.ldraw_library,
            resPrims="High",  # Import using high resolution primitives
            look="normal",  # Render to look realistic
            colourScheme="lgeo",  # Uses the LGEO colour scheme for realistic colours.
            flatten=True,  # In scene outliner, all parts are placed directly below the root - there's no tree of submodules
            smoothParts=True,  # Smooth  faces and add an edge-split modifier
            curvedWalls=True,  # Makes surfaces look slightly concave, for interesting reflections
            positionOnGround=True,  # Put model on ground at origin
            useLogoStuds=True,  # Shows the LEGO logo on each stud
            addEnvironment=False,  # Add environment texture for realistic look
            addGaps=False,  # Do not add a small space between each part
            importCameras=False,  # Do not import camera
        )

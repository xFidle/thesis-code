import logging
from pathlib import Path
from typing import ClassVar, override

from common.logger import silence

with silence():
    import bpy

from common.env import resolve_env_var_path
from renderer.blender_utils import BlenderUtils, capture_blender_extension_logging
from renderer.standardization.loader import BlenderLoader, FileExtension

logger = logging.getLogger(__name__)


class LDRLoader(BlenderLoader, register=True):
    """Loads LDraw-family files through the ImportLDraw Blender addon."""

    ADDON: ClassVar[str] = "io_scene_importldraw"
    EXTENSIONS: ClassVar[list[FileExtension]] = [FileExtension.LDR, FileExtension.MPD, FileExtension.L3B]

    class EnvVar:
        LDRAW_LIBRARY: ClassVar[str] = "LDRAW_LIBARY"

    class Selectors:
        PLANE: ClassVar[str] = "LegoGroundPlane"

    @override
    @capture_blender_extension_logging(regex=r".*\]\s+(.*)", dest_logger=logger)
    def load_model_to_scene(self, filename: Path) -> None:
        BlenderUtils.register_blender_addon(self.ADDON)
        bpy.ops.import_scene.importldraw(  # pyright: ignore
            filepath=str(filename),
            ldrawPath=str(resolve_env_var_path(self.EnvVar.LDRAW_LIBRARY)),
            resPrims="High",  # Import using high resolution primitives
            look="normal",  # Render to look realistic
            colourScheme="lgeo",  # Uses the LGEO colour scheme for realistic colours.
            flatten=True,  # In scene outliner, all parts are placed directly below the root - there's no tree of submodules
            smoothParts=True,  # Smooth  faces and add an edge-split modifier
            curvedWalls=True,  # Makes surfaces look slightly concave, for interesting reflections
            positionOnGround=True,  # Put model on ground at origin
            useLogoStuds=True,  # Shows the LEGO logo on each stud
            addEnvironment=True,  # Add environment texture for realistic look
            addGaps=False,  # Do not add a small space between each part
            importCameras=False,  # Do not import camera
        )
        BlenderUtils.remove_object(self.Selectors.PLANE)

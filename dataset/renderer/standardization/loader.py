from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, cast, override

import bpy
from bpy.types import Object, World  # pyright: ignore[reportMissingModuleSource]
from mathutils import Matrix, Vector

from renderer.standardization.blender_utils import capture_blender_extension_logging
from renderer.standardization.models import BoundingBox, LEGOModel, LEGOPart

logger = logging.getLogger(__name__)


class FileExtension(StrEnum):
    LDR = ".ldr"
    MPD = ".mpd"
    L3B = ".l3b"
    LXF = ".lxf"
    ZMBX = ".zmbx"


def _resolve_env_var_path(var: str) -> Path:
    value = os.getenv(var)
    if value is None:
        raise RuntimeError(f"Missing {var} in environment")

    path = Path(value)
    if not path.exists():
        raise RuntimeError(f"{var} points at a missing path: {path}")

    return path


_REGISTRY: dict[FileExtension, type[BlenderLoader]] = {}


class BlenderLoader(ABC):
    ADDON: ClassVar[str]
    EXTENSIONS: ClassVar[list[FileExtension]]

    def __init_subclass__(cls, register: bool = True, **kw: dict[str, Any]) -> None:
        super().__init_subclass__()
        if register:
            for ext in cls.EXTENSIONS:
                _REGISTRY[ext] = cls

    @abstractmethod
    def load_model_to_scene(self, filename: Path) -> None: ...

    @contextmanager
    def load(self, filename: Path) -> Generator[LEGOModel]:
        try:
            bpy.ops.wm.read_homefile(use_empty=True)
            if not bpy.context.scene.world:
                bpy.context.scene.world = cast(World, bpy.data.worlds.new("World"))  # pyright: ignore

            self.load_model_to_scene(filename)

            parts: list[LEGOPart] = []
            for o in cast(Sequence[Object], bpy.context.scene.objects):
                bbox = BoundingBox.from_corners([Vector(c) for c in o.bound_box], Matrix(o.matrix_world))
                parts.append(LEGOPart(o.name, bbox))

            model = LEGOModel(parts)
            logger.debug(f"Loaded {filename.stem!r} composed of {len(model.parts)} parts")

            yield model

        finally:
            for obj in cast(Sequence[Object], bpy.context.scene.objects):
                bpy.data.objects.remove(obj, do_unlink=True)  # pyright: ignore
            logger.debug(f"Removed {filename.stem!r} from scene")

    def register_blender_addon(self, addon: str) -> None:
        bpy.ops.preferences.addon_enable(module=addon)
        logger.debug(f"Registered {addon!r} addon")


class ZMBXLoader(BlenderLoader):
    ADDON: ClassVar[str] = "mecabricks lite"
    EXTENSIONS: ClassVar[list[FileExtension]] = [FileExtension.ZMBX]

    @override
    @capture_blender_extension_logging(regex=r"(?i)\b(DEBUG|INFO|WARN|ERROR)\b\s*:?\s*(.*)", dest_logger=logger)
    def load_model_to_scene(self, filename: Path) -> None:
        self.register_blender_addon(self.ADDON)
        bpy.ops.import_mecabricks.zmbx(filepath=str(filename))  # pyright: ignore


class LDRLoader(BlenderLoader, register=True):
    ADDON: ClassVar[str] = "io_scene_importldraw"
    EXTENSIONS: ClassVar[list[FileExtension]] = [FileExtension.LDR, FileExtension.MPD, FileExtension.L3B]

    class EnvVar:
        LDRAW_LIBRARY: ClassVar[str] = "LDRAW_LIBARY"

    class Selectors:
        PLANE: ClassVar[str] = "LegoGroundPlane"

    @override
    @capture_blender_extension_logging(regex=r".*\]\s+(.*)", dest_logger=logger)
    def load_model_to_scene(self, filename: Path) -> None:
        self.register_blender_addon(self.ADDON)
        bpy.ops.import_scene.importldraw(  # pyright: ignore
            filepath=str(filename),
            ldrawPath=str(_resolve_env_var_path(self.EnvVar.LDRAW_LIBRARY)),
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
        self._remove_ground_plane()

    def _remove_ground_plane(self) -> None:
        objs = cast(Mapping[str, Object], bpy.data.objects)
        assert self.Selectors.PLANE in objs

        to_delete = objs[self.Selectors.PLANE]
        bpy.data.objects.remove(to_delete, do_unlink=True)  # pyright: ignore
        logger.debug(f"Removed {self.Selectors.PLANE} from scene")


class LXFLoader(LDRLoader, register=True):
    EXTENSIONS: ClassVar[list[FileExtension]] = [FileExtension.LXF]

    class EnvVar(LDRLoader.EnvVar):
        LXF2LDR: ClassVar[str] = "LXF2LDR"

    @override
    def load_model_to_scene(self, filename: Path) -> None:
        with self.convert_to_ldr(filename) as temp_ldr:
            return super().load_model_to_scene(temp_ldr)

    @contextmanager
    def convert_to_ldr(self, filename: Path) -> Generator[Path]:
        lxf2ldr = _resolve_env_var_path(self.EnvVar.LXF2LDR)

        program = f"{lxf2ldr}/cli/lxf2ldr"
        ldrxml = ("--ldrawxml", f"{lxf2ldr}/common/ldraw.xml")
        decors = ("--decors", f"{lxf2ldr}/common/decors_lxf2ldr.yaml")

        with tempfile.NamedTemporaryFile() as tf:
            subprocess.run([program, *ldrxml, *decors, filename], check=True, stdout=tf)
            logger.info(f"Converted {filename.stem!r} to ldr format")
            yield Path(tf.name)


def get_loader_by_file_extension(file_extension: FileExtension) -> type[BlenderLoader]:
    return _REGISTRY[file_extension]

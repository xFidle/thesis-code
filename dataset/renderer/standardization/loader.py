from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, cast

from common.logger import silence

with silence():
    import bpy
    from bpy.types import Object, World  # pyright: ignore[reportMissingModuleSource]
    from mathutils import Matrix, Vector
    from mathutils.bvhtree import BVHTree

from renderer.blender_utils import BlenderUtils
from renderer.standardization.models import BoundingBox, Intersectable, LEGOModel, LEGOPart

logger = logging.getLogger(__name__)


class FileExtension(StrEnum):
    LDR = ".ldr"
    MPD = ".mpd"
    L3B = ".l3b"
    LXF = ".lxf"
    ZMBX = ".zmbx"


_REGISTRY: dict[FileExtension, type[BlenderLoader]] = {}


@dataclass(frozen=True)
class Tree(Intersectable[BVHTree]):
    data: BVHTree

    def __and__(self, other: Intersectable[BVHTree]) -> Any | None:
        return self.data.overlap(other.data)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]


class BlenderLoader(ABC):
    """Base class for format-specific scene importers; subclasses register themselves for their file extensions."""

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
            BlenderUtils.flatten_to_scene_collection()

            parts: list[LEGOPart] = []
            for obj in cast(Sequence[Object], bpy.data.objects):
                if obj.type != "MESH":
                    BlenderUtils.remove_object(obj.name)
                    continue

                BlenderUtils.unlink_parent(obj.name)
                bbox = BoundingBox.from_corners([Vector(c) for c in obj.bound_box], Matrix(obj.matrix_world))
                tree = Tree(BlenderUtils.create_bvh_tree(obj.name))
                parts.append(LEGOPart(obj.name, bbox, tree))

            model = LEGOModel(parts)
            logger.debug(f"Loaded {filename.stem!r} composed of {len(model.parts)} parts")

            yield model

        finally:
            names = [o.name for o in cast(Sequence[Object], bpy.data.objects)]
            for name in names:
                BlenderUtils.remove_object(name)
            logger.debug(f"Removed {filename.stem!r} from scene")


def get_loader_by_file_extension(file_extension: FileExtension) -> type[BlenderLoader]:
    return _REGISTRY[file_extension]

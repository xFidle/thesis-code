from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, cast

import numpy as np
from scipy.spatial import ConvexHull

from common.streams import silence
from preprocessing.standardization.config import SharedConfig

with silence():
    import bpy
    from bpy.types import Object, World  # pyright: ignore[reportMissingModuleSource]
    from mathutils.bvhtree import BVHTree  # pyright: ignore[reportMissingModuleSource]

from preprocessing import blender_scene_utils
from preprocessing.standardization.models import BoundingBox, Intersectable, LEGOModel, LEGOPart, Points

logger = logging.getLogger(__name__)


class FileExtension(StrEnum):
    """Model formats the pipeline knows how to open, keyed by the suffix a loader registers for."""

    LDR = ".ldr"
    MPD = ".mpd"
    L3B = ".l3b"
    LXF = ".lxf"
    ZMBX = ".zmbx"


_REGISTRY: dict[FileExtension, type[BlenderLoader]] = {}


@dataclass(frozen=True)
class Tree(Intersectable[BVHTree]):
    """Narrow phase backed by the part's real mesh: precise where a bounding box only approximates."""

    data: BVHTree
    vertices: Points

    def __and__(self, other: Intersectable[BVHTree]) -> Any | None:
        return self.data.overlap(other.data)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]

    def within(self, other: Intersectable[BVHTree], margin: float) -> bool:
        if self & other:
            return True
        if margin <= 0:
            return False
        other = cast(Tree, other)
        return self._probe(other, margin) or other._probe(self, margin)

    def _probe(self, other: Tree, margin: float) -> bool:
        return any(
            other.data.find_nearest(co, margin)[0] is not None  # pyright: ignore[reportUnknownMemberType]
            for co in self.vertices
        )


class BlenderLoader(ABC):
    """Base class for format-specific scene importers; subclasses register themselves for their file extensions."""

    ADDON: ClassVar[str]
    EXTENSIONS: ClassVar[list[FileExtension]]
    # Local up axis of every imported part in local coordinates system.
    # 'zmbx' and 'ldr' follow different conventions.
    UP_AXIS: ClassVar[tuple[float, float, float]]

    def __init__(self, cfg: SharedConfig) -> None:
        self.cfg = cfg

    def __init_subclass__(cls, register: bool = True, **kw: dict[str, Any]) -> None:
        """Claim every extension the subclass declares, so importing it is enough to make it reachable."""
        super().__init_subclass__()
        if register:
            for ext in cls.EXTENSIONS:
                _REGISTRY[ext] = cls

    @abstractmethod
    def load_model_to_scene(self, filename: Path) -> None:
        """Import the file into the current scene however this format demands."""

    @contextmanager
    def load(self, filename: Path) -> Generator[LEGOModel]:
        """
        Open the file in an empty scene and yield it as a model of parts, then strip the scene again.
        The model borrows the scene it was measured in, so it is only valid inside the with-block.
        """
        try:
            bpy.ops.wm.read_homefile(use_empty=True)
            if not bpy.context.scene.world:
                bpy.context.scene.world = cast(World, bpy.data.worlds.new("World"))  # pyright: ignore

            self.load_model_to_scene(filename)
            blender_scene_utils.flatten_to_scene_collection()

            parts: list[LEGOPart] = []
            for obj in cast(Sequence[Object], bpy.data.objects):
                if obj.type != "MESH":
                    blender_scene_utils.remove_object(obj.name)
                    continue

                blender_scene_utils.unlink_parent(obj.name)
                bbox = BoundingBox.from_corners(np.array(obj.bound_box), np.array(obj.matrix_world))
                bvh, vertices = blender_scene_utils.create_bvh_tree(obj.name)
                up = np.array(obj.matrix_world)[:3, :3] @ np.array(self.UP_AXIS)

                parts.append(
                    LEGOPart(
                        name=obj.name,
                        vertices=vertices[ConvexHull(vertices).vertices],
                        up=up / np.linalg.norm(up),
                        bbox=bbox,
                        mesh=Tree(bvh, vertices),
                    )
                )

            model = LEGOModel(parts)
            logger.debug(f"Loaded {filename.stem!r} composed of {len(model.parts)} parts")

            yield model

        finally:
            names = [o.name for o in cast(Sequence[Object], bpy.data.objects)]
            for name in names:
                blender_scene_utils.remove_object(name)
            logger.debug(f"Removed {filename.stem!r} from scene")


def get_loader_by_file_extension(file_extension: FileExtension) -> type[BlenderLoader]:
    """
    The loader registered for this extension.
    Loaders register on import, so they are imported on first lookup.
    """
    from preprocessing.standardization import loaders  # noqa: F401

    return _REGISTRY[file_extension]

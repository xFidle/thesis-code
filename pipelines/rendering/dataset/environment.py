# type: ignore
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from common.logger import capture_stream_logging
from common.streams import silence

with silence():
    import bpy
    from bpy.types import Node, Nodes

    import blenderproc as bproc

import logging

import numpy as np
import numpy.typing as npt
from typing_extensions import override

from rendering.dataset.camera import Camera
from rendering.dataset.config import AssetsConfig
from rendering.dataset.model import ModelOutline

logger = logging.getLogger(__name__)


@capture_stream_logging(dest_logger=logger, scope="BLENDERPROC")
def _load_blend(file: Path) -> list[bproc.types.MeshObject]:
    return bproc.loader.load_blend(str(file))


@capture_stream_logging(dest_logger=logger, scope="BLENDERPROC")
def _unload_blend(objs: list[bproc.types.MeshObject]) -> None:
    bproc.object.delete_multiple(objs, remove_all_offspring=True)
    bpy.data.orphans_purge()


@contextmanager
def blender_model(file: Path) -> Generator[ModelOutline]:
    def _world_points(meshes: list[bproc.types.MeshObject]) -> npt.NDArray[np.float64]:
        points: list[npt.NDArray[np.float64]] = []
        for mesh in meshes:
            # Blender stores coordinates as continuous array
            # [x1, y1, z1, x2, y2, z2, ...], so they need to be rearranged
            vertices = mesh.get_mesh().vertices
            coords = np.empty(len(vertices) * 3)
            vertices.foreach_get("co", coords)
            matrix = np.asarray(mesh.get_local2world_mat(), dtype=np.float64)
            points.append(coords.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
        return np.concatenate(points)

    objs = _load_blend(file)
    try:
        meshes = [o for o in objs if isinstance(o, bproc.types.MeshObject)]
        yield ModelOutline.from_points(model_id=file.stem, points=_world_points(meshes))
    finally:
        _unload_blend(objs)


@dataclass(frozen=True)
class FrameContext:
    camera: Camera


class SceneElement(ABC):
    @abstractmethod
    def apply(self, ctx: FrameContext) -> None: ...
    @abstractmethod
    def revoke(self) -> None: ...
    @abstractmethod
    def manifest(self, ctx: FrameContext) -> dict[str, Any]: ...


class BackgroundMesh(SceneElement):
    def __init__(self, file: Path) -> None:
        self.file = file
        self._obj: bproc.types.MeshObject | None = None

    def _load(self) -> bproc.types.MeshObject:
        # Loaded lazily on first use and reused afterwards, revoke only hides it
        if self._obj is None:
            objs = cast(list[bproc.types.Struct], bproc.loader.load_blend(str(self.file)))
            self._obj = cast(bproc.types.MeshObject, bproc.filter.one_by_attr(objs, "name", self.file.stem))
        self._obj.hide(hide_object=False)
        return self._obj

    @override
    def apply(self, ctx: FrameContext) -> None:
        self._load()

    @override
    def revoke(self) -> None:
        if self._obj is not None:
            self._obj.hide(hide_object=True)

    @override
    def manifest(self, ctx: FrameContext) -> dict[str, Any]:
        return {"type": type(self).__name__, "file": str(self.file)}


class Floor(BackgroundMesh):
    def __init__(self, file: Path, bounds: npt.NDArray[np.float64]) -> None:
        super().__init__(file)
        self.bounds = bounds

    @override
    def manifest(self, ctx: FrameContext) -> dict[str, Any]:
        return super().manifest(ctx)

    def is_perimeter_outside_view(self, camera: Camera, samples_per_side: int = 20) -> bool:
        (x_lo, y_lo, _), (x_hi, y_hi, z) = (map(float, corner) for corner in self.bounds)
        tx, ty = np.linspace(x_lo, x_hi, samples_per_side), np.linspace(y_lo, y_hi, samples_per_side)
        lo_x, hi_x = np.full(samples_per_side, x_lo), np.full(samples_per_side, x_hi)
        lo_y, hi_y = np.full(samples_per_side, y_lo), np.full(samples_per_side, y_hi)
        edges = [(tx, lo_y), (tx, hi_y), (lo_x, ty), (hi_x, ty)]
        points = np.concatenate([np.column_stack((x, y, np.full(samples_per_side, z))) for x, y in edges])
        x, y = camera.to_screen_coordinates(points)
        screen_points = np.column_stack((x, y))
        return bool((np.abs(screen_points) > 1).any(axis=1).all())


class Backdrop(BackgroundMesh):
    def __init__(self, file: Path) -> None:
        super().__init__(file)
        self._base_rotation: npt.NDArray[np.float64] | None = None

    @override
    def apply(self, ctx: FrameContext) -> None:
        obj = self._load()
        if self._base_rotation is None:
            self._base_rotation = obj.get_rotation_euler()
        obj.set_rotation_euler(self._base_rotation + np.array((0.0, 0.0, self._rotation_z(ctx))))

    @override
    def manifest(self, ctx: FrameContext) -> dict[str, Any]:
        return super().manifest(ctx) | {"rotation_z": round(np.degrees(self._rotation_z(ctx)), 2)}

    @staticmethod
    def _rotation_z(ctx: FrameContext) -> float:
        x, y = ctx.camera.direction[0], ctx.camera.direction[1]
        return np.arctan2(y, x)


class HDRI(SceneElement):
    def __init__(self, hdri: Path) -> None:
        self.hdri = hdri

    @override
    def apply(self, ctx: FrameContext) -> None:
        bproc.world.set_world_background_hdr_img(str(self.hdri))

    @override
    def revoke(self) -> None:
        world = bpy.context.scene.world
        nodes = cast(Nodes, world.node_tree.nodes)
        for node in cast(Sequence[Node], nodes):
            if node.bl_idname not in ["ShaderNodeBackground", "ShaderNodeOutputWorld"]:
                nodes.remove(node)

    @override
    def manifest(self, ctx: FrameContext) -> dict[str, Any]:
        return {"type": type(self).__name__, "file": str(self.hdri)}


class Library:
    def __init__(self, cfg: AssetsConfig) -> None:
        self.floor = Floor(cfg.floor, np.array(cfg.floor_bbox))
        self.backdrop = Backdrop(cfg.backdrop)
        self.hdris = [HDRI(file) for file in sorted([*cfg.hdris.glob("*/*.hdr"), *cfg.hdris.glob("*/*.exr")])]

    def sample(self, rng: np.random.Generator, ctx: FrameContext) -> Environment:
        background = self.floor if self.floor.is_perimeter_outside_view(ctx.camera) else self.backdrop
        hdri = self.hdris[rng.integers(len(self.hdris))]
        return Environment(ctx, [background, hdri])


@dataclass(frozen=True)
class Environment:
    ctx: FrameContext
    elements: list[SceneElement]

    @contextmanager
    @capture_stream_logging(dest_logger=logger, scope="BLENDERPROC")
    def apply(self) -> Generator[None]:
        applied: list[SceneElement] = []
        try:
            for element in self.elements:
                element.apply(self.ctx)
                applied.append(element)
            yield
        finally:
            for element in reversed(applied):
                element.revoke()

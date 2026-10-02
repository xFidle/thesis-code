from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
from bpy.types import Node, Nodes  # pyright: ignore[reportMissingModuleSource]
from typing_extensions import override

import blenderproc as bproc
from renderer.camera import Camera


@dataclass(frozen=True)
class BackgroundContext:
    camera: Camera


class Background:
    def __init__(self, obj: bproc.types.MeshObject) -> None:
        self.obj = obj

    def apply(self, ctx: BackgroundContext) -> None:
        self.obj.hide(hide_object=False)

    def remove(self) -> None:
        self.obj.hide(hide_object=True)


class Floor(Background):
    def __init__(self, obj: bproc.types.MeshObject):
        super().__init__(obj)
        bbox = obj.get_bound_box()
        self.bounds = np.stack((bbox.min(axis=0), bbox.max(axis=0)))

    @property
    def height(self) -> float:
        return float(self.bounds[1, 2])

    def is_perimeter_outside_view(self, camera: Camera, samples_per_side: int = 10) -> bool:
        (x_lo, y_lo, _), (x_hi, y_hi, z) = self.bounds
        tx, ty = np.linspace(x_lo, x_hi, samples_per_side), np.linspace(y_lo, y_hi, samples_per_side)
        lo_x, hi_x = np.full(samples_per_side, x_lo), np.full(samples_per_side, x_hi)
        lo_y, hi_y = np.full(samples_per_side, y_lo), np.full(samples_per_side, y_hi)
        edges = [(tx, lo_y), (tx, hi_y), (lo_x, ty), (hi_x, ty)]
        points = np.concatenate([np.column_stack((x, y, np.full(samples_per_side, z))) for x, y in edges])
        x, y = camera.to_screen_coordinates(points)
        screen_points = np.column_stack((x, y))
        return bool((np.abs(screen_points) > 1).any(axis=1).all())


class Backdrop(Background):
    def __init__(self, obj: bproc.types.MeshObject) -> None:
        self.obj = obj

    @override
    def apply(self, ctx: BackgroundContext) -> None:
        x, y = ctx.camera.direction[0], ctx.camera.direction[1]
        azimuth = np.arctan2(x, y)
        self.obj.set_rotation_euler(np.array((0.0, 0.0, azimuth)))
        self.obj.hide(hide_object=False)


@dataclass(frozen=True)
class HDRI(Background):
    path: Path

    @classmethod
    def sample(cls, rng: np.random.Generator, paths: Sequence[Path]) -> HDRI:
        return cls(paths[rng.integers(len(paths))])

    @override
    def apply(self, _: BackgroundContext) -> None:
        bproc.world.set_world_background_hdr_img(str(self.path))

    @override
    def remove(self) -> None:
        world = bpy.context.scene.world
        nodes = cast(Nodes, world.node_tree.nodes)
        for node in cast(Sequence[Node], nodes):
            if node.bl_idname not in ["ShaderNodeBackground", "ShaderNodeOutputWorld"]:
                nodes.remove(node)


@dataclass(frozen=True)
class AssetsConfig:
    floor_file: tuple[Path, str]
    backdrop_file: tuple[Path, str]
    hdris_dir: Path

    @classmethod
    def from_dict(cls, body: dict[str, Any]) -> AssetsConfig:
        floor_file, floor_collection_name = body["floor"]
        backdrop_file, backdrop_collection_name = body["backdrop"]
        hdris = body["hdris"]
        return AssetsConfig(
            floor_file=(Path(floor_file), floor_collection_name),
            backdrop_file=(Path(backdrop_file), backdrop_collection_name),
            hdris_dir=Path(hdris),
        )


@dataclass(frozen=True)
class Library:
    floor: Floor
    backdrop: Backdrop
    hdris: list[HDRI]

    @classmethod
    def load(cls, cfg: AssetsConfig) -> Library:
        floor = Floor(cls._load_mesh(cfg.floor_file[0], cfg.floor_file[1]))
        backdrop = Backdrop(cls._load_mesh(cfg.backdrop_file[0], cfg.backdrop_file[1]))
        # Hide backgrounds, blenderproc makes them as visible by default
        for background in [floor, backdrop]:
            background.remove()
        hdris = [HDRI(file) for file in sorted([*cfg.hdris_dir.glob("*/*.hdr"), *cfg.hdris_dir.glob("*/*.exr")])]
        return cls(floor, backdrop, hdris)

    @staticmethod
    def _load_mesh(path: Path, name: str) -> bproc.types.MeshObject:
        objs = cast(list[bproc.types.Struct], bproc.loader.load_blend(str(path)))
        return cast(bproc.types.MeshObject, bproc.filter.one_by_attr(objs, "name", name))


@dataclass(frozen=True)
class Environment:
    background: Background
    hdri: HDRI

    @classmethod
    def sample(cls, rng: np.random.Generator, lib: Library, camera: Camera) -> Environment:
        background = lib.floor if lib.floor.is_perimeter_outside_view(camera) else lib.backdrop
        hdri = lib.hdris[rng.integers(len(lib.hdris))]
        return cls(background, hdri)

    @contextmanager
    def apply(self, ctx: BackgroundContext) -> Iterator[None]:
        self.background.apply(ctx)
        self.hdri.apply(ctx)
        try:
            yield
        finally:
            self.background.remove()
            self.hdri.remove()

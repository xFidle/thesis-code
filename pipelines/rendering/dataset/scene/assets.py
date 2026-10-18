# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false

from __future__ import annotations

import tomllib
from abc import ABC
from pathlib import Path
from typing import ClassVar, cast

import numpy as np
import numpy.typing as npt
from typing_extensions import override

from common.streams import silence

with silence():
    import blenderproc as bproc  # pyright: ignore[reportMissingTypeStubs]

from rendering.dataset.config import AssetsConfig


class Asset(ABC):
    def __init__(self, file: Path) -> None:
        self.file = file


class MeshAsset(Asset):
    def __init__(self, file: Path) -> None:
        self._mesh: bproc.types.MeshObject | None = None
        super().__init__(file)

    def load(self) -> bproc.types.MeshObject:
        if self._mesh is None:
            objs = cast(list[bproc.types.Struct], bproc.loader.load_blend(str(self.file)))
            self._mesh = cast(bproc.types.MeshObject, bproc.filter.one_by_attr(objs, "name", self.file.stem))
        return self._mesh


class FloorAsset(MeshAsset):
    def __init__(self, file: Path, max_side: float) -> None:
        self.max_side = max_side
        self._base_scale: npt.NDArray[np.float64] | None = None
        super().__init__(file)

    @override
    def load(self) -> bproc.types.MeshObject:
        if not self._mesh:
            self._mesh = super().load()
            self._base_scale = self._mesh.get_scale()
        return self._mesh

    def set_in_space(self, location: tuple[float, float], rotation: float, scale: tuple[float, float]) -> None:
        mesh = self.load()
        assert self._base_scale is not None
        mesh.set_location(np.array((*location, 0.0)))
        mesh.set_rotation_euler(np.array((0.0, 0.0, rotation)))
        mesh.set_scale(np.array((*scale, self._base_scale[2])))


class BackdropAsset(MeshAsset):
    def __init__(self, file: Path) -> None:
        self._base_rotation: npt.NDArray[np.float64] | None = None
        super().__init__(file)

    @override
    def load(self) -> bproc.types.MeshObject:
        if not self._mesh:
            self._mesh = super().load()
            self._base_rotation = self._mesh.get_rotation_euler()
        return self._mesh

    def set_yaw(self, yaw: float) -> None:
        mesh = self.load()
        assert self._base_rotation is not None
        mesh.set_rotation_euler(self._base_rotation + np.array((0.0, 0.0, yaw)))


class HDRIAsset(Asset): ...


class MaterialAsset(Asset):
    FILE_PATTERNS: ClassVar[list[str]] = ["diff", "diffuse", "col", "albedo"]

    @classmethod
    def is_usable(cls, directory: Path) -> bool:
        return directory.is_dir() and any(True for p in cls.FILE_PATTERNS for _ in directory.glob(f"*{p}*"))


class FocusPoint:
    def __init__(self) -> None:
        self._focus_point: bproc.types.Entity | None = None

    def load(self) -> bproc.types.Entity:
        if self._focus_point is None:
            self._focus_point = bproc.object.create_empty("focus_point")
        return self._focus_point


class PointLight:
    def __init__(self, index: int) -> None:
        self.index = index
        self._light: bproc.types.Light | None = None

    def load(self) -> bproc.types.Light:
        if self._light is None:
            self._light = bproc.types.Light("POINT", name=f"point_light_{self.index}")
            self._light.set_energy(0.0)
            self._light.blender_obj.visible_camera = False
        return self._light


class Library:
    def __init__(self, cfg: AssetsConfig) -> None:
        self.floor = FloorAsset(cfg.floor, cfg.floor_metadata.bbox_max_dimensions)
        self.backdrop = BackdropAsset(cfg.backdrop)
        self.focus_point = FocusPoint()
        self.point_lights = [PointLight(i) for i in range(cfg.light_metadata.total_lights)]
        self.hdris = [
            HDRIAsset(file)
            for file in sorted([*cfg.hdris.glob("*/*.hdr"), *cfg.hdris.glob("*/*.exr")])
            if file.parent.name in self._read_toml(cfg.hdris_list)["hdris"]
        ]
        self.material_groups: list[list[MaterialAsset]] = [
            [MaterialAsset(cfg.materials / n) for n in sorted(names) if MaterialAsset.is_usable(cfg.materials / n)]
            for names in self._read_toml(cfg.materials_list).values()
        ]
        if not self.material_groups or not self.hdris:
            materials = sum(len(g) for g in self.material_groups)
            raise ValueError(
                f"No usable assets: {materials} materials, {len(self.hdris)} hdris, use 'blenderproc download' to fill missing data"
            )

    @staticmethod
    def _read_toml(file: Path) -> dict[str, set[str]]:
        with open(file, "rb") as file_handle:
            groups = tomllib.load(file_handle)
        return groups

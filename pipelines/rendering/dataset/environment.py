# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Unpack, cast

from common.logger import capture_stream_logging_context_manager
from common.streams import silence

with silence():
    import bpy
    from bpy.types import Node, Nodes  # pyright: ignore[reportMissingModuleSource]

    import blenderproc as bproc  # pyright: ignore[reportMissingTypeStubs]

import logging
from typing import NotRequired, TypedDict

import numpy as np
import numpy.typing as npt
from typing_extensions import override

from rendering.dataset.camera import Camera
from rendering.dataset.config import AssetsConfig, HDRISamplingConfig
from rendering.dataset.model import ModelOutline

logger = logging.getLogger(__name__)


@capture_stream_logging_context_manager(dest_logger=logger, scope="BLENDERPROC")
@contextmanager
def blender_model(file: Path) -> Generator[ModelOutline]:
    def _world_points(meshes: list[bproc.types.MeshObject]) -> npt.NDArray[np.float64]:
        points: list[npt.NDArray[np.float64]] = []
        for mesh in meshes:
            # Blender stores coordinates as continuous array
            # [x1, y1, z1, x2, y2, z2, ...], so they need to be rearranged
            vertices = mesh.get_mesh().vertices
            coords = np.empty(len(vertices) * 3)  # pyright: ignore
            vertices.foreach_get("co", coords)  # pyright: ignore
            matrix = np.asarray(mesh.get_local2world_mat(), dtype=np.float64)  # pyright: ignore
            points.append(coords.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
        return np.concatenate(points)

    objs = bproc.loader.load_blend(str(file))
    try:
        meshes = [o for o in objs if isinstance(o, bproc.types.MeshObject)]
        yield ModelOutline.from_points(model_id=file.stem, points=_world_points(meshes))
    finally:
        bproc.object.delete_multiple(objs, remove_all_offspring=True)
        bpy.data.orphans_purge()


class ApplyKwargs(TypedDict):
    camera: NotRequired[Camera]
    background: NotRequired[BackgroundMesh]
    hdri_params: NotRequired[HDRIRandomizedParams]


class RevokeKwargs(TypedDict):
    background: NotRequired[BackgroundMesh]


class SceneElement(ABC):
    @abstractmethod
    def apply(self, **kwargs: Unpack[ApplyKwargs]) -> None: ...
    @abstractmethod
    def revoke(self, **kwargs: Unpack[RevokeKwargs]) -> None: ...
    @abstractmethod
    def manifest(self) -> dict[str, Any]: ...


class BackgroundMesh(SceneElement):
    def __init__(self, file: Path) -> None:
        self.file = file
        self._obj: bproc.types.MeshObject | None = None

    def load(self) -> bproc.types.MeshObject:
        # Loaded lazily on first use and reused afterwards, revoke only hides it
        if self._obj is None:
            objs = cast(list[bproc.types.Struct], bproc.loader.load_blend(str(self.file)))
            self._obj = cast(bproc.types.MeshObject, bproc.filter.one_by_attr(objs, "name", self.file.stem))
        self._obj.hide(hide_object=False)
        return self._obj

    @override
    def apply(self, **kwargs: Unpack[ApplyKwargs]) -> None:
        _ = self.load()

    @override
    def revoke(self, **kwargs: Unpack[RevokeKwargs]) -> None:
        if self._obj is not None:
            self._obj.hide(hide_object=True)

    @override
    def manifest(self) -> dict[str, Any]:
        return {"type": type(self).__name__, "file": str(self.file)}


class Floor(BackgroundMesh):
    def __init__(self, file: Path, bounds: npt.NDArray[np.float64]) -> None:
        super().__init__(file)
        self.bounds = bounds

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
    def apply(self, **kwargs: Unpack[ApplyKwargs]) -> None:
        backdrop = self.load()
        if self._base_rotation is None:
            self._base_rotation = backdrop.get_rotation_euler()
        camera = kwargs.get("camera")
        assert camera is not None, "Backdrop.apply requires the 'camera' kwarg"
        backdrop.set_rotation_euler(self._base_rotation + np.array((0.0, 0.0, self._rotation_z(camera))))

    @staticmethod
    def _rotation_z(camera: Camera) -> float:
        x, y = camera.direction[0], camera.direction[1]
        return np.arctan2(y, x)


class Material(SceneElement):
    MATERIAL_FILE_PATTERNS: ClassVar[list[str]] = ["diff", "diffuse", "col", "albedo"]

    def __init__(self, directory: Path, uv_coordinates: float) -> None:
        self.directory = directory
        self.uv_coordinates = uv_coordinates

    @override
    def apply(self, **kwargs: Unpack[ApplyKwargs]) -> None:
        background = kwargs.get("background")
        assert background is not None, "Material.apply requires the 'background' kwarg"
        mesh = background.load()
        material = cast(
            list[bproc.types.Material],
            bproc.loader.load_haven_mat(folder_path=self.directory.parent, used_assets=[self.directory.stem]),
        )[0]
        mesh.add_uv_mapping("cube")
        mesh.scale_uv_coordinates(self.uv_coordinates)
        mesh.replace_materials(cast(bpy.types.Material, material))

    @override
    def revoke(self, **kwargs: Unpack[RevokeKwargs]) -> None:
        background = kwargs.get("background")
        assert background is not None, "Material.revoke requires the 'background' kwarg"
        mesh = background.load()
        mesh.clear_materials()

    @override
    def manifest(self) -> dict[str, Any]:
        return {"type": type(self).__name__, "material": str(self.directory)}


@dataclass
class HDRIRandomizedParams:
    strength: float
    rotation: float

    @classmethod
    def generate_uniformly(cls, rng: np.random.Generator, cfg: HDRISamplingConfig) -> HDRIRandomizedParams:
        strength = rng.uniform(cfg.strength_range[0], cfg.strength_range[1])
        rotation = rng.uniform(np.radians(cfg.rotation_range_deg[0]), np.radians(cfg.rotation_range_deg[1]))
        return cls(strength, rotation)


class HDRI(SceneElement):
    def __init__(self, file: Path) -> None:
        self.file = file

    @override
    def apply(self, **kwargs: Unpack[ApplyKwargs]) -> None:
        params = kwargs.get("hdri_params")
        assert params is not None, "HDRI.apply requires "
        bproc.world.set_world_background_hdr_img(
            str(self.file), strength=params.strength, rotation_euler=[0.0, 0.0, params.rotation]
        )

    @override
    def revoke(self, env: Environment) -> None:
        world = bpy.context.scene.world
        nodes = cast(Nodes, world.node_tree.nodes)
        for node in cast(Sequence[Node], nodes):
            if node.bl_idname not in ["ShaderNodeBackground", "ShaderNodeOutputWorld"]:
                nodes.remove(node)

    @override
    def manifest(self) -> dict[str, Any]:
        return {"type": type(self).__name__, "file": str(self.file)}


class Library:
    def __init__(self, cfg: AssetsConfig) -> None:
        self.floor = Floor(cfg.floor, np.array(cfg.metadata.floor_bbox))
        self.backdrop = Backdrop(cfg.backdrop)
        self.hdris = [
            HDRI(file)
            for file in sorted([*cfg.hdris.glob("*/*.hdr"), *cfg.hdris.glob("*/*.exr")])
            if file.parent.name in self._read_names(cfg.hdris_list)
        ]
        logger.info(cfg.metadata.floor_bbxox_max_dimensions)
        self.materials = [
            Material(directory, cfg.metadata.floor_bbxox_max_dimensions / 2)
            for directory in sorted([*cfg.materials.glob("*")])
            if directory.is_dir()
            and directory.name in self._read_names(cfg.materials_list)
            and any(True for p in Material.MATERIAL_FILE_PATTERNS for _ in directory.glob(f"*{p}*"))
        ]
        if not self.materials or not self.hdris:
            raise ValueError(
                f"No usable assets: {len(self.materials)} materials, {len(self.hdris)} hdris, use 'blenderproc download' to fill missing data"
            )

    def sample(self, rng: np.random.Generator, camera: Camera, hdri_cfg: HDRISamplingConfig) -> Environment:
        background = self.floor if self.floor.is_perimeter_outside_view(camera) else self.backdrop
        hdri = self.hdris[rng.integers(len(self.hdris))]
        hdri_params = HDRIRandomizedParams.generate_uniformly(rng, hdri_cfg)
        material = self.materials[rng.integers(len(self.materials))] if isinstance(background, Floor) else None
        return Environment(camera, background, hdri, material)

    @staticmethod
    def _read_names(file: Path) -> set[str]:
        lines = (line.split("#")[0].strip() for line in file.read_text().splitlines())
        return {line for line in lines if line}


@dataclass(frozen=True)
class Environment:
    camera: Camera
    background: BackgroundMesh
    hdri: HDRI
    material: Material | None

    @property
    def scene_elements(self) -> list[SceneElement]:
        base: list[SceneElement] = [self.background, self.hdri]
        if self.material is not None:
            base.append(self.material)
        return base

    @capture_stream_logging_context_manager(dest_logger=logger, scope="BLENDERPROC")
    @contextmanager
    def apply(self) -> Generator[None]:
        applied: list[SceneElement] = []
        try:
            for element in self.scene_elements:
                element.apply(self)
                applied.append(element)
            yield
        finally:
            for element in reversed(applied):
                element.revoke(self)

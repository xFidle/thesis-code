# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false

from __future__ import annotations

import colorsys
import math
from abc import ABC, abstractmethod
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, ClassVar, cast

from PIL import Image

from common.logger import capture_stream_logging, capture_stream_logging_context_manager
from common.streams import silence

with silence():
    import bpy
    from bpy.types import Node, Nodes  # pyright: ignore[reportMissingModuleSource]

    import blenderproc as bproc  # pyright: ignore[reportMissingTypeStubs]

import logging

import numpy as np
import numpy.typing as npt
from typing_extensions import override

from rendering.dataset.camera import PinholeCamera
from rendering.dataset.config import (
    AssetsConfig,
    HDRISamplingConfig,
    PaintSamplingConfig,
)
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


class SceneElement(ABC):
    @abstractmethod
    def apply(self) -> None: ...
    @abstractmethod
    def revoke(self) -> None: ...
    @abstractmethod
    def manifest(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class FloorPlacement(SceneElement):
    @dataclass(frozen=True)
    class PlacementParams:
        center: tuple[float, float]
        side: float
        angle: float

    mesh: FloorAsset
    params: PlacementParams

    @classmethod
    def covering(cls, mesh: FloorAsset, camera: PinholeCamera) -> FloorPlacement:
        hits = camera.corner_rays_plane_intersection(np.array((0.0, 0.0, 1.0)), np.zeros(3))
        frame = camera.heading_frame()
        local = hits[:, :2] @ frame.T
        lo, hi = local.min(axis=0), local.max(axis=0)
        center = ((lo + hi) / 2) @ frame
        e_u = frame[0]
        return cls(mesh, cls.PlacementParams((center[0], center[1]), (hi - lo).max(), np.arctan2(e_u[1], e_u[0])))

    def fills_view(self) -> bool:
        return self.params.side <= self.mesh.max_side

    @override
    def apply(self) -> None:
        half = self.params.side / 2
        self.mesh.set_in_space(self.params.center, self.params.angle, (half, half))
        self.mesh.load().hide(hide_object=False)

    @override
    def revoke(self) -> None:
        self.mesh.load().hide(hide_object=True)

    @override
    def manifest(self) -> dict[str, Any]:
        return {"type": "floor", "file": str(self.mesh.file), **asdict(self.params)}


@dataclass(frozen=True)
class BackdropPlacement(SceneElement):
    @dataclass(frozen=True)
    class BackdropParams:
        yaw: float

    mesh: BackdropAsset
    params: BackdropParams

    @classmethod
    def facing(cls, mesh: BackdropAsset, camera: PinholeCamera) -> BackdropPlacement:
        x, y = camera.direction[0], camera.direction[1]
        return cls(mesh, BackdropPlacement.BackdropParams(float(np.arctan2(y, x))))

    @override
    def apply(self) -> None:
        self.mesh.set_yaw(self.params.yaw)
        self.mesh.load().hide(hide_object=False)

    @override
    def revoke(self) -> None:
        self.mesh.load().hide(hide_object=True)

    @override
    def manifest(self) -> dict[str, Any]:
        return {"type": "backdrop", "file": str(self.mesh.file), "yaw": self.params.yaw}


@dataclass(frozen=True)
class Surface(SceneElement):
    material: MaterialAsset
    target: FloorAsset

    @override
    def apply(self) -> None:
        material = cast(
            list[bproc.types.Material],
            bproc.loader.load_haven_mat(folder_path=self.material.file.parent, used_assets=[self.material.file.stem]),
        )[0]
        self.target.load().replace_materials(cast(bpy.types.Material, material))

    @override
    def revoke(self) -> None:
        self.target.load().clear_materials()

    @override
    def manifest(self) -> dict[str, Any]:
        return {"type": "material", "directory": str(self.material.file)}


@dataclass(frozen=True)
class Paint(SceneElement):
    @dataclass(frozen=True)
    class PaintParams:
        rgb: tuple[float, float, float]
        roughness: float

    target: BackdropAsset
    params: PaintParams

    @staticmethod
    def generate_params_uniformly(rng: np.random.Generator, cfg: PaintSamplingConfig) -> PaintParams:
        hue = rng.uniform(0.0, 1.0)
        saturation = cfg.saturation_range.uniform_one(rng)
        value = cfg.value_range.uniform_one(rng)
        roughness = cfg.roughness_range.uniform_one(rng)
        return Paint.PaintParams(colorsys.hsv_to_rgb(hue, saturation, value), roughness)

    @override
    def apply(self) -> None:
        material = bproc.material.create("paint")
        material.set_principled_shader_value("Base Color", [*self.params.rgb, 1.0])  # pyright: ignore[reportArgumentType]
        material.set_principled_shader_value("Roughness", self.params.roughness)
        self.target.load().replace_materials(cast(bpy.types.Material, material))

    @override
    def revoke(self) -> None:
        mesh = self.target.load()
        materials = mesh.get_materials()
        for material in materials:
            if material is not None:
                cast(bpy.types.BlendDataMaterials, bpy.data.materials).remove(material.blender_obj)
        mesh.clear_materials()

    @override
    def manifest(self) -> dict[str, Any]:
        return {"type": "paint", **asdict(self.params)}


@dataclass(frozen=True)
class Lighting(SceneElement):
    @dataclass(frozen=True)
    class HDRIParams:
        strength: float
        rotation: float

    hdri: HDRIAsset
    params: HDRIParams

    @staticmethod
    def generate_params_uniformly(rng: np.random.Generator, cfg: HDRISamplingConfig) -> HDRIParams:
        strength = cfg.strength_range.uniform_one(rng)
        rotation = cfg.rotation_range_deg.uniform_one(rng, convert=math.radians)
        return Lighting.HDRIParams(strength, rotation)

    @override
    def apply(self) -> None:
        bproc.world.set_world_background_hdr_img(
            str(self.hdri.file), strength=self.params.strength, rotation_euler=[0.0, 0.0, self.params.rotation]
        )

    @override
    def revoke(self) -> None:
        world = bpy.context.scene.world
        nodes = cast(Nodes, world.node_tree.nodes)
        for node in cast(Sequence[Node], nodes):
            if node.bl_idname not in ["ShaderNodeBackground", "ShaderNodeOutputWorld"]:
                nodes.remove(node)

    @override
    def manifest(self) -> dict[str, Any]:
        return {"type": "hdri", "file": str(self.hdri.file), **asdict(self.params)}


@dataclass(frozen=True)
class Camera(SceneElement):
    camera: PinholeCamera

    @override
    def apply(self) -> None:
        bproc.camera.add_camera_pose(self.camera.transformation_matrix)
        bproc.camera.set_intrinsics_from_blender_params(lens=self.camera.params.fov_longer_side, lens_unit="FOV")

    @override
    def revoke(self) -> None:
        pass

    @override
    def manifest(self) -> dict[str, Any]:
        return self.camera.manifest()


class Library:
    def __init__(self, cfg: AssetsConfig) -> None:
        self.floor = FloorAsset(cfg.floor, cfg.floor_metadata.bbox_max_dimensions)
        self.backdrop = BackdropAsset(cfg.backdrop)
        self.hdris = [
            HDRIAsset(file)
            for file in sorted([*cfg.hdris.glob("*/*.hdr"), *cfg.hdris.glob("*/*.exr")])
            if file.parent.name in self._read_names(cfg.hdris_list)
        ]
        self.materials = [
            MaterialAsset(directory)
            for directory in sorted([*cfg.materials.glob("*")])
            if directory.name in self._read_names(cfg.materials_list) and MaterialAsset.is_usable(directory)
        ]
        if not self.materials or not self.hdris:
            raise ValueError(
                f"No usable assets: {len(self.materials)} materials, {len(self.hdris)} hdris, use 'blenderproc download' to fill missing data"
            )

    def generate_scene(
        self,
        rng: np.random.Generator,
        pinhole_camera: PinholeCamera,
        *,
        hdri_cfg: HDRISamplingConfig,
        paint_cfg: PaintSamplingConfig,
    ) -> Scene:
        camera = Camera(pinhole_camera)
        hdri = self.hdris[rng.integers(len(self.hdris))]
        lighting = Lighting(hdri, Lighting.generate_params_uniformly(rng, hdri_cfg))

        floor = FloorPlacement.covering(self.floor, pinhole_camera)
        if floor.fills_view():
            background = floor
            material = self.materials[rng.integers(len(self.materials))]
            surface = Surface(material, self.floor)
        else:
            background = BackdropPlacement.facing(self.backdrop, pinhole_camera)
            surface = Paint(self.backdrop, Paint.generate_params_uniformly(rng, paint_cfg))

        elements = (camera, lighting, background, surface)
        return Scene(elements)

    @staticmethod
    def _read_names(file: Path) -> set[str]:
        lines = (line.split("#")[0].strip() for line in file.read_text().splitlines())
        return {line for line in lines if line}


@dataclass(frozen=True)
class Scene:
    elements: tuple[SceneElement, ...]

    @capture_stream_logging_context_manager(dest_logger=logger, scope="BLENDERPROC")
    @contextmanager
    def apply(self) -> Generator[None]:
        applied: list[SceneElement] = []
        try:
            for element in self.elements:
                element.apply()
                applied.append(element)
            yield
        finally:
            for element in reversed(applied):
                element.revoke()

    @capture_stream_logging(dest_logger=logger, scope="BLENDERPROC")
    def render(self) -> Image.Image:
        bproc.utility.reset_keyframes()
        with self.apply():
            output = bproc.renderer.render()
        return Image.fromarray(output["colors"][0])

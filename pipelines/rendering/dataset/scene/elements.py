# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false

from __future__ import annotations

import colorsys
import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, TypeAlias, cast

import numpy as np
import numpy.typing as npt
from typing_extensions import override

from common.streams import silence
from rendering.dataset.model import ModelOutline

with silence():
    import bpy
    from bpy.types import Node, Nodes  # pyright: ignore[reportMissingModuleSource]

    import blenderproc as bproc  # pyright: ignore[reportMissingTypeStubs]

import logging

from rendering.dataset.camera import PinholeCamera
from rendering.dataset.config import (
    DustSamplingConfig,
    HDRISamplingConfig,
    LightSamplingConfig,
    PaintSamplingConfig,
    SurfaceSamplingConfig,
)
from rendering.dataset.output import dict_rounding_factory
from rendering.dataset.scene.assets import (
    BackdropAsset,
    FloorAsset,
    FocusPoint,
    HDRIAsset,
    MaterialAsset,
    PointLight,
)

logger = logging.getLogger(__name__)

_Sockets: TypeAlias = Mapping[str, bpy.types.NodeSocket]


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
        return {
            "type": "floor",
            "file": str(self.mesh.file),
            **asdict(self.params, dict_factory=dict_rounding_factory),
        }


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
        return {
            "type": "backdrop",
            "file": str(self.mesh.file),
            **asdict(self.params, dict_factory=dict_rounding_factory),
        }


@dataclass(frozen=True)
class Surface(SceneElement):
    @dataclass(frozen=True)
    class SurfaceParams:
        rotation_deg: float
        hue_shift: float
        saturation: float
        value: float

        @classmethod
        def generate_uniformly(cls, rng: np.random.Generator, cfg: SurfaceSamplingConfig) -> Surface.SurfaceParams:
            return cls(
                rotation_deg=cfg.rotation_range_deg.uniform_one(rng),
                hue_shift=cfg.hue_shift_range.uniform_one(rng),
                saturation=cfg.saturation_range.uniform_one(rng),
                value=cfg.value_range.uniform_one(rng),
            )

    material: MaterialAsset
    target: FloorAsset
    params: SurfaceParams

    @override
    def apply(self) -> None:
        material = cast(
            list[bproc.types.Material],
            bproc.loader.load_haven_mat(folder_path=self.material.file.parent, used_assets=[self.material.file.stem]),
        )[0]
        self._randomize(material)
        self.target.load().replace_materials(cast(bpy.types.Material, material))

    @override
    def revoke(self) -> None:
        self.target.load().clear_materials()

    @override
    def manifest(self) -> dict[str, Any]:
        return {
            "type": "material",
            "directory": str(self.material.file),
            **asdict(self.params, dict_factory=dict_rounding_factory),
        }

    def _randomize(self, material: bproc.types.Material) -> None:
        mapping = cast(_Sockets, material.get_the_one_node_with_type("Mapping").inputs)
        cast(bpy.types.NodeSocketVector, mapping["Rotation"]).default_value = (
            0.0,
            0.0,
            math.radians(self.params.rotation_deg),
        )
        base_color = cast(bpy.types.NodeSocket, material.get_principled_shader_value("Base Color"))
        hsv = material.new_node("ShaderNodeHueSaturation")
        inputs = cast(_Sockets, hsv.inputs)
        cast(bpy.types.NodeSocketFloat, inputs["Hue"]).default_value = 0.5 + self.params.hue_shift
        cast(bpy.types.NodeSocketFloat, inputs["Saturation"]).default_value = self.params.saturation
        cast(bpy.types.NodeSocketFloat, inputs["Value"]).default_value = self.params.value
        material.link(base_color, inputs["Color"])
        material.set_principled_shader_value("Base Color", cast(_Sockets, hsv.outputs)["Color"])


@dataclass(frozen=True)
class Paint(SceneElement):
    @dataclass(frozen=True)
    class PaintParams:
        rgb: tuple[float, float, float]
        roughness: float

        @classmethod
        def generate_uniformly(cls, rng: np.random.Generator, cfg: PaintSamplingConfig) -> Paint.PaintParams:
            hue = rng.uniform(0.0, 1.0)
            saturation = cfg.saturation_range.uniform_one(rng)
            value = cfg.value_range.uniform_one(rng)
            roughness = cfg.roughness_range.uniform_one(rng)
            return cls(colorsys.hsv_to_rgb(hue, saturation, value), roughness)

    target: BackdropAsset
    params: PaintParams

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
        return {
            "type": "paint",
            **asdict(self.params, dict_factory=dict_rounding_factory),
        }


@dataclass(frozen=True)
class Lighting(SceneElement):
    @dataclass(frozen=True)
    class HDRIParams:
        strength: float
        rotation_deg: float

        @classmethod
        def generate_uniformly(cls, rng: np.random.Generator, cfg: HDRISamplingConfig) -> Lighting.HDRIParams:
            strength = cfg.strength_range.uniform_one(rng)
            rotation = cfg.rotation_range_deg.uniform_one(rng)
            return cls(strength, rotation)

    hdri: HDRIAsset
    params: HDRIParams

    @override
    def apply(self) -> None:
        bproc.world.set_world_background_hdr_img(
            str(self.hdri.file),
            strength=self.params.strength,
            rotation_euler=[0.0, 0.0, math.radians(self.params.rotation_deg)],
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
        return {
            "type": "hdri",
            "file": str(self.hdri.file),
            **asdict(self.params, dict_factory=dict_rounding_factory),
        }


@dataclass(frozen=True)
class Lamp(SceneElement):
    @dataclass(frozen=True)
    class LightParams:
        azimuth_deg: float
        elevation_deg: float
        distance: float
        intensity: float
        size: float
        temperature: float

        @classmethod
        def generate_uniformly(cls, rng: np.random.Generator, cfg: LightSamplingConfig) -> Lamp.LightParams:
            azimuth = cfg.azimuth_range_deg.uniform_one(rng)
            elevation = cfg.elevation_range_deg.uniform_one(rng)
            distance = cfg.distance_range.uniform_one(rng)
            intensity = cfg.intensity_range.uniform_one(rng)
            size = cfg.size_range.uniform_one(rng)
            temperature = cfg.temperature_range_k.uniform_one(rng)
            return cls(azimuth, elevation, distance, intensity, size, temperature)

        @property
        def azimuth(self) -> float:
            return math.radians(self.azimuth_deg)

        @property
        def elevation(self) -> float:
            return math.radians(self.elevation_deg)

        @property
        def direction(self) -> npt.NDArray[np.float64]:
            return np.array(
                (
                    np.cos(self.elevation) * np.cos(self.azimuth),
                    np.cos(self.elevation) * np.sin(self.azimuth),
                    np.sin(self.elevation),
                )
            )

        def distance_scaled_by_model_radius(self, model: ModelOutline) -> float:
            return float(model.radius) * self.distance

        def size_scaled_by_model_radius(self, model: ModelOutline) -> float:
            return float(model.radius) * self.size

        def energy(self, model: ModelOutline) -> float:
            return 4 * np.pi * self.intensity * self.distance_scaled_by_model_radius(model) ** 2

        def location(self, model: ModelOutline) -> npt.NDArray[np.float64]:
            x, y, z = model.center + self.distance_scaled_by_model_radius(model) * self.direction
            return np.array((x, y, z))

        @property
        def rgb(self) -> list[float]:
            """Random algorithm taken from internet :)"""
            t = self.temperature / 100
            if t <= 66:
                r = 255.0
                g = 99.4708025861 * math.log(t) - 161.1195681661
                b = 0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307
            else:
                r = 329.698727446 * (t - 60) ** -0.1332047592
                g = 288.1221695283 * (t - 60) ** -0.0755148492
                b = 255.0
            r, g, b = (min(max(c, 0.0), 255.0) / 255 for c in (r, g, b))
            return [r, g, b]

    point_light: PointLight
    params: LightParams
    model: ModelOutline
    enabled: bool

    @override
    def apply(self) -> None:
        light = self.point_light.load()
        if self.enabled:
            light.set_location(self.params.location(self.model))
            light.set_energy(self.params.energy(self.model))
            light.set_radius(self.params.size_scaled_by_model_radius(self.model))
            light.set_color(self.params.rgb)
        else:
            light.set_energy(0.0)

    @override
    def revoke(self) -> None:
        light = self.point_light.load()
        light.set_energy(0.0)

    @override
    def manifest(self) -> dict[str, Any]:
        return {"type": "lamp", **asdict(self.params, dict_factory=dict_rounding_factory)}


@dataclass(frozen=True)
class Camera(SceneElement):
    pinhole_camera: PinholeCamera
    model: ModelOutline
    focus_point: FocusPoint

    @override
    def apply(self) -> None:
        bproc.camera.add_camera_pose(self.pinhole_camera.transformation_matrix)
        bproc.camera.set_intrinsics_from_blender_params(
            lens=self.pinhole_camera.params.fov_longer_side, lens_unit="FOV"
        )
        focus_point = self.focus_point.load()
        focus_point.set_location(self.pinhole_camera.focus_target(self.model.hull))
        bproc.camera.add_depth_of_field(focus_point, self.pinhole_camera.params.fstop)

    @override
    def revoke(self) -> None:
        pass

    @override
    def manifest(self) -> dict[str, Any]:
        return self.pinhole_camera.manifest()


def install_dust(materials: Iterable[bpy.types.Material]) -> None:
    """
    Rewires nodes hierarchy created by 'bproc.material.add_dust' to avoid using UV coordinates.
    Redirects postion in 3D space directly to output Vector. Should be ran once the model is loaded.
    After installing dust material, its configuration can be change by adjusting socket inputs.
    """
    for material in materials:
        nodes = cast(Sequence[Node], material.node_tree.nodes) if material.use_nodes else []
        outputs = [n for n in nodes if isinstance(n, bpy.types.ShaderNodeOutputMaterial)]
        if len(outputs) == 1:
            with silence(2):
                bproc.material.add_dust(bproc.types.Material(material), strength=0.0)
            for n in nodes:
                if not (isinstance(n, bpy.types.ShaderNodeGroup) and "Dust strength" in cast(_Sockets, n.inputs)):
                    continue

                tree = n.node_tree
                group_nodes = cast(Sequence[Node], tree.nodes)
                geometry = next(g for g in group_nodes if isinstance(g, bpy.types.ShaderNodeNewGeometry))
                mapping = next(g for g in group_nodes if isinstance(g, bpy.types.ShaderNodeMapping))
                cast(bpy.types.NodeLinks, tree.links).new(
                    cast(_Sockets, geometry.outputs)["Position"], cast(_Sockets, mapping.inputs)["Vector"]
                )


@dataclass(frozen=True)
class Dust(SceneElement):
    @dataclass(frozen=True)
    class DustParams:
        strength: float
        texture_scale: float

    params: DustParams

    @staticmethod
    def generate_params_uniformly(rng: np.random.Generator, cfg: DustSamplingConfig) -> DustParams:
        return Dust.DustParams(cfg.strength_range.uniform_one(rng), cfg.texture_scale_range.uniform_one(rng))

    @override
    def apply(self) -> None:
        self._set(self.params.strength, self.params.texture_scale)

    @override
    def revoke(self) -> None:
        self._set(0.0, self.params.texture_scale)

    @override
    def manifest(self) -> dict[str, Any]:
        return {"type": "dust", **asdict(self.params, dict_factory=dict_rounding_factory)}

    def _set(self, strength: float, ts: float) -> None:
        for material in cast(Sequence[bpy.types.Material], bpy.data.materials):
            nodes = cast(Sequence[Node], material.node_tree.nodes) if material.use_nodes else []
            for n in nodes:
                if not (isinstance(n, bpy.types.ShaderNodeGroup) and "Dust strength" in cast(_Sockets, n.inputs)):
                    continue
                inputs = cast(_Sockets, n.inputs)
                cast(bpy.types.NodeSocketFloat, inputs["Dust strength"]).default_value = strength
                cast(bpy.types.NodeSocketVector, inputs["Texture scale"]).default_value = (ts, ts, ts)

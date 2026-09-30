from __future__ import annotations

import os
from abc import abstractmethod
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Protocol, cast

import numpy as np
import numpy.typing as npt
import typer
from scipy.spatial import ConvexHull
from typing_extensions import override

os.environ["USE_EXTERNAL_BPY_MODULE"] = "1"
import blenderproc as bproc

bproc.init()

from mathutils import Euler, Vector


@dataclass(frozen=True)
class Range:
    low: float
    high: float


@dataclass(frozen=True)
class PipelineConfig:
    azimuths: int
    images_per_set: int
    framing_rounds: int
    seed: int
    offset_range: Range
    elevation_range_rad: Range
    fill_range: Range
    camera_roll_range_rad: Range

    @classmethod
    def from_toml(cls) -> PipelineConfig:
        return cls()


@dataclass(frozen=True)
class ModelOutline:
    outline: ConvexHull

    @classmethod
    def from_meshes(cls, meshes: list[bproc.types.MeshObject]) -> ModelOutline:
        points = []
        for mesh in meshes:
            # Blender stores coordinates as continuous array
            # [x1, y1, z1, x2, y2, z2, ...], so they need to be rearranged
            vertices = mesh.get_mesh().vertices
            coords = np.empty(len(vertices) * 3)
            vertices.foreach_get("co", coords)
            matrix = mesh.get_local2world_mat()
            points.append(coords.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
        points = np.concatenate(points)
        return cls(outline=ConvexHull(points))

    @property
    def center(self) -> npt.NDArray[np.float64]:
        return self.outline.points.mean(axis=0)

    @property
    def radius(self) -> np.float64:
        return np.linalg.norm(self.outline.points - self.center, axis=1).max()


@dataclass(frozen=True)
class Camera:
    fov: tuple[float, float]
    direction: npt.NDArray[np.float64]
    rotation_matrix: npt.NDArray[np.float64]
    location: npt.NDArray[np.float64]

    @classmethod
    def sample(
        cls,
        rng: np.random.Generator,
        cfg: PipelineConfig,
        model: ModelOutline,
        fov: tuple[float, float],
        sample: int | None,
    ) -> Camera:
        direction = cls._sample_direction(rng, cfg, sample if sample else rng.integers(0, cfg.azimuths))
        rotation_matrix = cls._sample_rotation(rng, cfg, direction)
        location = cls._sample_location(rng, cfg, model, fov, direction, rotation_matrix)
        return Camera(fov, direction, rotation_matrix, location)

    def to_screen_coordinates(self, points: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], npt.NDArray]:
        right, up, forward = self.rotation_matrix[:, 0], self.rotation_matrix[:, 1], -self.rotation_matrix[:, 2]
        fov_x, fov_y = self.fov
        tan_x, tan_y = np.tan(fov_x / 2), np.tan(fov_y / 2)
        rel = points - self.location
        x_c, y_c, z_c = rel @ right, rel @ up, rel @ forward
        x, y = x_c / (z_c * tan_x), y_c / (z_c * tan_y)
        return x, y

    @staticmethod
    def _sample_direction(rng: np.random.Generator, cfg: PipelineConfig, sample: int) -> npt.NDArray[np.float64]:
        azimuth = ((sample + rng.uniform()) / cfg.azimuths) * 2 * np.pi
        elevation = rng.uniform(cfg.elevation_range_rad.low, cfg.elevation_range_rad.high)
        x = np.cos(elevation) * np.cos(azimuth)
        y = np.cos(elevation) * np.sin(azimuth)
        z = np.sin(elevation)
        return np.array((x, y, z))

    @staticmethod
    def _sample_rotation(
        rng: np.random.Generator, cfg: PipelineConfig, direction: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        rotation_matrix = Vector(cast(tuple[float, float, float], -direction)).to_track_quat("-Z", "Y").to_matrix()
        inplane_rot = rng.uniform(np.radians(cfg.camera_roll_range_rad.low), np.radians(cfg.camera_roll_range_rad.high))
        rotation_matrix @= Euler(Vector((0.0, 0.0, inplane_rot))).to_matrix()
        return np.array(rotation_matrix)

    @staticmethod
    def _sample_location(
        rng: np.random.Generator,
        cfg: PipelineConfig,
        model: ModelOutline,
        fov: tuple[float, float],
        direction: npt.NDArray[np.float64],
        rotation_matrix: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        fill = rng.uniform(cfg.fill_range.low, cfg.fill_range.high)
        offset_x, offset_y = rng.uniform(cfg.offset_range.low, cfg.offset_range.high, 2) * (1 - fill)

        right, up, forward = rotation_matrix[:, 0], rotation_matrix[:, 1], -rotation_matrix[:, 2]
        fov_x, fov_y = fov
        tan_x, tan_y = np.tan(fov_x / 2), np.tan(fov_y / 2)

        location = model.center + direction * model.radius / np.sin(min(fov_x, fov_y) / 2)
        for _ in range(cfg.framing_rounds):
            rel = model.outline.points - location
            x_c, y_c, z_c = rel @ right, rel @ up, rel @ forward
            x, y = x_c / (z_c * tan_x), y_c / (z_c * tan_y)

            middle_x, middle_y = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
            size = max(x.max() - x.min(), y.max() - y.min()) / 2
            depth = np.median(z_c)

            dx, dy, dz = (
                right * (middle_x - offset_x) * depth * tan_x,
                up * (middle_y - offset_y) * depth * tan_y,
                forward * (1 - size / fill) * depth,
            )
            location = location + dx + dy + dz

        return location


class Background(Protocol):
    @abstractmethod
    def apply(self, camera: Camera) -> None: ...
    @abstractmethod
    def finish(self) -> None: ...


@dataclass(frozen=True)
class Floor(Background):
    obj: bproc.types.MeshObject
    bounds: npt.NDArray[np.float64]

    @classmethod
    def from_mesh(cls, obj: bproc.types.MeshObject) -> Floor:
        box = obj.get_bound_box()
        return cls(obj, np.stack((box.min(axis=0), box.max(axis=0))))

    @property
    def height(self) -> float:
        return float(self.bounds[1, 2])

    @override
    def apply(self, _: Camera) -> None:
        self.obj.hide(hide_object=False)

    @override
    def finish(self) -> None:
        self.obj.hide(hide_object=True)

    def covers_whole_screen(self, camera: Camera, samples_per_side: int = 10) -> bool:
        (x_lo, y_lo, _), (x_hi, y_hi, z) = self.bounds
        tx, ty = np.linspace(x_lo, x_hi, samples_per_side), np.linspace(y_lo, y_hi, samples_per_side)
        lo_x, hi_x = np.full(samples_per_side, x_lo), np.full(samples_per_side, x_hi)
        lo_y, hi_y = np.full(samples_per_side, y_lo), np.full(samples_per_side, y_hi)
        edges = [(tx, lo_y), (tx, hi_y), (lo_x, ty), (hi_x, ty)]
        points = np.concatenate([np.column_stack((x, y, np.full(samples_per_side, z))) for x, y in edges])
        x, y = camera.to_screen_coordinates(points)
        screen_points = np.column_stack((x, y))
        return bool((np.abs(screen_points) > 1).any(axis=1).all())


@dataclass(frozen=True)
class Backdrop(Background):
    obj: bproc.types.MeshObject

    @classmethod
    def from_mesh(cls, obj: bproc.types.MeshObject) -> Backdrop:
        return cls(obj)

    @override
    def apply(self, camera: Camera) -> None:
        x, y = camera.direction[0], camera.direction[1]
        azimuth = np.arctan2(x, y)
        self.obj.set_rotation_euler(np.array((0.0, 0.0, azimuth)))
        self.obj.hide(hide_object=False)

    @override
    def finish(self) -> None:
        self.obj.hide(hide_object=True)


@dataclass(frozen=True)
class HDRI:
    path: Path

    @classmethod
    def sample(cls, rng: np.random.Generator, paths: Sequence[Path]) -> HDRI:
        return cls(paths[rng.integers(len(paths))])

    def apply(self) -> None:
        bproc.world.set_world_background_hdr_img(str(self.path))

    @staticmethod
    def discover(directory: Path) -> list[Path]:
        return sorted([*directory.glob("*/*.hdr"), *directory.glob("*/*.exr")])


@dataclass(frozen=True)
class Environment:
    background: Background
    hdri: HDRI

    @classmethod
    def sample(
        cls, rng: np.random.Generator, camera: Camera, floor: Floor, backdrop: Backdrop, hdris: Sequence[Path]
    ) -> Environment:
        background = floor if floor.covers_whole_screen(camera) else backdrop
        return cls(background, HDRI.sample(rng, hdris))

    @contextmanager
    def apply(self, camera: Camera, target: npt.NDArray[np.float64]) -> Iterator[None]:
        self.background.apply(camera)
        self.hdri.apply()
        try:
            yield
        finally:
            self.background.finish()


def load_mesh(path: Path, name: str) -> bproc.types.MeshObject:
    objs = cast(list[bproc.types.Struct], bproc.loader.load_blend(str(path)))
    return cast(bproc.types.MeshObject, bproc.filter.one_by_attr(objs, "name", name))


app = typer.Typer(
    name="render",
    help="Run rendering pipeline to generate dataset",
)
Model = Annotated[
    Path,
    typer.Option(
        "--scene",
        "-s",
        help="Standardized blender scene holding LEGO model",
        metavar="<file>",
        exists=True,
        dir_okay=False,
        file_okay=True,
    ),
]
Config = Annotated[
    Path,
    typer.Option(
        "--config",
        "-c",
        help="File holding the .toml config for standardization",
        metavar="<file>",
        exists=True,
        dir_okay=False,
        file_okay=True,
    ),
]
OutputDir = Annotated[
    Path,
    typer.Option(
        "--output-dir",
        "-o",
        help="Output dir where dataset should be saved",
        metavar="<directory>",
        exists=True,
        dir_okay=True,
        file_okay=False,
    ),
]


@app.command()
def render(model: Model, config: Config, output_dir: OutputDir) -> None:
    cfg = PipelineConfig(
        images_per_set=5,
        seed=67,
        azimuths=8,
        framing_rounds=3,
        offset_range=Range(-0.5, 0.5),
        fill_range=Range(0.6, 0.8),
        elevation_range_rad=Range(np.radians(5), np.radians(60)),
        camera_roll_range_rad=Range(np.radians(-15), np.radians(-15)),
    )
    rng = np.random.default_rng(seed=cfg.seed)
    scene = bproc.loader.load_blend(str(model))
    outline = ModelOutline.from_meshes([o for o in scene if isinstance(o, bproc.types.MeshObject)])
    floor = Floor.from_mesh(load_mesh(Path("assets/models/floor.blend"), "floor"))
    backdrop = Backdrop.from_mesh(load_mesh(Path("assets/models/backdrop.blend"), "backdroop"))
    hdris = HDRI.discover(Path("assets/hdris"))
    target = np.array((outline.center[0], outline.center[1], floor.height))

    fov = bproc.camera.get_fov()
    bproc.renderer.set_output_format(enable_transparency=False)
    for i in range(cfg.images_per_set):
        bproc.utility.reset_keyframes()
        camera = Camera.sample(rng, cfg, outline, fov, i)
        environment = Environment.sample(rng, camera, floor, backdrop, hdris)
        cam2world_matrix = bproc.math.build_transformation_mat(camera.location, camera.rotation_matrix)
        bproc.camera.add_camera_pose(cam2world_matrix)
        with environment.apply(camera, target):
            data = bproc.renderer.render()
        bproc.writer.write_hdf5(str(output_dir), data, append_to_existing_output=True)


# TODO: parse config (look what could be useful)
# physics + floors + backdrop + config (today)

# add floor or studio to scene bazed on azimuth
# texture the floor or studio
# write context manager for using bproc (imports)
# sample hdris, different one for each photo
# add dust, roughness (on materials), shininess, blur? (inspect blenderproc what could be done)


def main() -> None:
    app()


if __name__ == "__main__":
    main()

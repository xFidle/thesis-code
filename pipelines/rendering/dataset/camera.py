from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from rendering.dataset.config import CameraSamplingConfig
from rendering.dataset.model import ModelOutline


@dataclass(frozen=True)
class ScreenExtent:
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @classmethod
    def of(cls, x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> ScreenExtent:
        return cls(x.min(), x.max(), y.min(), y.max())

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    @property
    def middle(self) -> tuple[float, float]:
        return (self.x_min + self.x_max) / 2, (self.y_min + self.y_max) / 2


@dataclass(frozen=True)
class BBox:
    x_center: float
    y_center: float
    width: float
    height: float

    @classmethod
    def from_screen_extent(cls, extent: ScreenExtent) -> BBox:
        """Convert an NDC screen extent into a normalized, top-left-origin image bounding box."""
        assert -1 <= extent.x_min and extent.x_max <= 1
        assert -1 <= extent.y_min and extent.y_max <= 1

        u_min, u_max = (extent.x_min + 1) / 2, (extent.x_max + 1) / 2
        v_min, v_max = (1 - extent.y_max) / 2, (1 - extent.y_min) / 2
        return cls(
            x_center=(u_min + u_max) / 2,
            y_center=(v_min + v_max) / 2,
            width=u_max - u_min,
            height=v_max - v_min,
        )

    def manifest(self) -> dict[str, Any]:
        return {
            "x_center": round(self.x_center, 4),
            "y_center": round(self.y_center, 4),
            "width": round(self.width, 4),
            "height": round(self.height, 4),
        }


@dataclass(frozen=True)
class CameraRandomizedParams:
    azimuth: float
    elevation: float
    roll: float
    fill: float
    offset: tuple[float, float]

    @classmethod
    def generate_uniformly(
        cls, rng: np.random.Generator, cfg: CameraSamplingConfig, azimuth_bin: int
    ) -> CameraRandomizedParams:
        azimuth = ((azimuth_bin + rng.uniform()) / cfg.azimuths) * 2 * np.pi
        elevation = rng.uniform(math.radians(cfg.elevation_range_deg[0]), math.radians(cfg.elevation_range_deg[1]))
        roll = rng.uniform(math.radians(cfg.roll_range_deg[0]), math.radians(cfg.roll_range_deg[1]))
        fill = rng.uniform(cfg.fill_range[0], cfg.fill_range[1])
        offset_x, offset_y = rng.uniform(cfg.offset_range[0], cfg.offset_range[1], 2)
        return CameraRandomizedParams(azimuth, elevation, roll, fill, (offset_x, offset_y))


@dataclass(frozen=True)
class Camera:
    fov: tuple[float, float]
    direction: npt.NDArray[np.float64]
    rotation_matrix: npt.NDArray[np.float64]
    location: npt.NDArray[np.float64]
    params: CameraRandomizedParams

    @classmethod
    def sample(
        cls,
        rng: np.random.Generator,
        cfg: CameraSamplingConfig,
        model: ModelOutline,
        fov: tuple[float, float],
        azimuth_bin: int,
    ) -> Camera:
        """Sample a random camera pose within the given azimuth bin that frames the model at the sampled fill and offset."""
        params = CameraRandomizedParams.generate_uniformly(rng, cfg, azimuth_bin)
        direction = cls._direction(params)
        rotation_matrix = cls._rotation(direction, params)
        location = cls._location(cfg, model, fov, direction, rotation_matrix, params)
        return cls(fov, direction, rotation_matrix, location, params)

    def manifest(self) -> dict[str, Any]:
        return {
            "fov": np.round(self.fov, 2).tolist(),
            "offset": np.round(self.params.offset, 2).tolist(),
            "location": np.round(self.location, 2).tolist(),
            "fill": round(self.params.fill, 2),
            "azimuth_deg": round(np.degrees(self.params.azimuth), 2),
            "elevation_deg": round(np.degrees(self.params.elevation), 2),
            "roll_deg": round(np.degrees(self.params.roll), 2),
        }

    def heading_frame(self) -> npt.NDArray[np.float64]:
        """Return the ground-plane basis (right, forward) aligned with the camera's horizontal heading."""
        e_v =-self.direction[:2] / np.linalg.norm(self.direction[:2])
        e_u = np.array((e_v[1], -e_v[0]))
        return np.stack((e_u, e_v))

    def corner_rays_plane_intersection(
        self,
        plane_normal: npt.NDArray[np.float64],
        plane_point: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Return the points where the view frustum's corner rays hit the plane, NaN for corners that miss it."""
        corners = np.array([(-1, -1), (-1, 1), (1, 1), (1, -1)])
        right, up, forward = self.rotation_matrix[:, 0], self.rotation_matrix[:, 1], -self.rotation_matrix[:, 2]
        fov_x, fov_y = self.fov
        tan_x, tan_y = np.tan(fov_x / 2), np.tan(fov_y / 2)
        # 'corners[:, :1] instead of corners[:, 0] to enable broadcasting'
        rays = forward + corners[:, :1] * tan_x * right + corners[:, 1:] * tan_y * up
        t_raw = ((plane_point - self.location) @ plane_normal) / (rays @ plane_normal)
        t = np.where(np.isfinite(t_raw) & (t_raw > 0), t_raw, np.nan)
        return self.location + t[:, None] * rays

    def bbox(self, points: npt.NDArray[np.float64]) -> BBox:
        return BBox.from_screen_extent(self.to_screen_extent(points))

    def to_screen_extent(self, points: npt.NDArray[np.float64]) -> ScreenExtent:
        return ScreenExtent.of(*self.to_screen_coordinates(points))

    def to_screen_coordinates(
        self,
        points: npt.NDArray[np.float64],
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Project world points onto normalized screen coordinates, where the visible frame spans [-1, 1]."""
        right, up, forward = self.rotation_matrix[:, 0], self.rotation_matrix[:, 1], -self.rotation_matrix[:, 2]
        fov_x, fov_y = self.fov
        tan_x, tan_y = np.tan(fov_x / 2), np.tan(fov_y / 2)
        rel = points - self.location
        x_c, y_c, z_c = rel @ right, rel @ up, rel @ forward
        x, y = x_c / (z_c * tan_x), y_c / (z_c * tan_y)
        return x, y

    @property
    def transformation_matrix(self) -> npt.NDArray[np.float64]:
        mat = np.eye(4)
        mat[:3, 3] = self.location
        mat[:3, :3] = self.rotation_matrix
        return mat

    @staticmethod
    def _direction(params: CameraRandomizedParams) -> npt.NDArray[np.float64]:
        elevation, azimuth = params.elevation, params.azimuth
        x = np.cos(elevation) * np.cos(azimuth)
        y = np.cos(elevation) * np.sin(azimuth)
        z = np.sin(elevation)
        return np.array((x, y, z))

    @staticmethod
    def _rotation(direction: npt.NDArray[np.float64], params: CameraRandomizedParams) -> npt.NDArray[np.float64]:
        roll = params.roll
        z_axis = direction / np.linalg.norm(direction)
        up = np.array([0.0, 0.0, 1.0])
        x_axis = np.cross(up, z_axis)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        rotation_matrix = np.column_stack((x_axis, y_axis, z_axis))
        c, s = np.cos(roll), np.sin(roll)
        roll_matrix = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return rotation_matrix @ roll_matrix

    @staticmethod
    def _location(
        cfg: CameraSamplingConfig,
        model: ModelOutline,
        fov: tuple[float, float],
        direction: npt.NDArray[np.float64],
        rotation_matrix: npt.NDArray[np.float64],
        params: CameraRandomizedParams,
    ) -> npt.NDArray[np.float64]:
        offset, fill = params.offset, params.fill
        right, up, forward = rotation_matrix[:, 0], rotation_matrix[:, 1], -rotation_matrix[:, 2]
        fov_x, fov_y = fov
        tan_x, tan_y = np.tan(fov_x / 2), np.tan(fov_y / 2)
        offset_x, offset_y = np.array(offset) * (1 - fill)

        location: npt.NDArray[np.float64] = model.center + direction * model.radius / np.sin(min(fov_x, fov_y) / 2)
        for _ in range(cfg.framing_rounds):
            rel = model.outline.points - location
            x_c, y_c, z_c = rel @ right, rel @ up, rel @ forward
            assert (z_c > 0).all()
            x, y = x_c / (z_c * tan_x), y_c / (z_c * tan_y)

            extent = ScreenExtent.of(x, y)
            middle_x, middle_y = extent.middle
            size = max(extent.width, extent.height) / 2
            depth = np.median(z_c)

            dx, dy, dz = (
                right * (middle_x - offset_x) * depth * tan_x,
                up * (middle_y - offset_y) * depth * tan_y,
                forward * (1 - size / fill) * depth,
            )
            location = location + dx + dy + dz

        return location

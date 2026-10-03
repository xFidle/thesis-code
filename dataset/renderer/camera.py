from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from renderer.config import CameraPositionConfig
from renderer.model import ModelOutline


@dataclass(frozen=True)
class CameraRandomizedParams:
    azimuth: float
    elevation: float
    roll: float
    fill: float
    offset: tuple[float, float]

    @classmethod
    def generate_uniformly(
        cls, rng: np.random.Generator, cfg: CameraPositionConfig, azimuth_bin: int
    ) -> CameraRandomizedParams:
        azimuth = ((azimuth_bin + rng.uniform()) / cfg.azimuths) * 2 * np.pi
        elevation = rng.uniform(np.radians(cfg.elevation_range_deg[0]), np.radians(cfg.elevation_range_deg[1]))
        roll = rng.uniform(np.radians(cfg.roll_range_deg[0]), np.radians(cfg.roll_range_deg[1]))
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
        cfg: CameraPositionConfig,
        model: ModelOutline,
        fov: tuple[float, float],
        azimuth_bin: int,
    ) -> Camera:
        params = CameraRandomizedParams.generate_uniformly(rng, cfg, azimuth_bin)
        direction = cls._direction(params)
        rotation_matrix = cls._rotation(direction, params)
        location = cls._location(cfg, model, fov, direction, rotation_matrix, params)
        return Camera(fov, direction, rotation_matrix, location, params)

    def manifest(self) -> dict[str, Any]:
        return {
            "fov": np.round(self.fov, 2).tolist(),
            "offset": np.round(self.params.offset, 2).tolist(),
            "fill": round(self.params.fill, 2),
            "azimuth_deg": round(np.degrees(self.params.azimuth), 2),
            "elevation_deg": round(np.degrees(self.params.elevation), 2),
            "roll_deg": round(float(np.degrees(self.params.roll)), 2),
        }

    def to_screen_coordinates(self, points: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], npt.NDArray]:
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
        cfg: CameraPositionConfig,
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

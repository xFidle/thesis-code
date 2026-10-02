from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from renderer.model import ModelOutline


@dataclass(frozen=True)
class CameraPositionConfig:
    azimuths: int
    framing_rounds: int
    offset_range: tuple[float, float]
    fill_range: tuple[float, float]
    elevation_range_deg: tuple[float, float]
    roll_range_deg: tuple[float, float]

    @classmethod
    def from_dict(cls, body: dict[str, Any]) -> CameraPositionConfig:
        return CameraPositionConfig(
            azimuths=body["azimuths"],
            framing_rounds=body["framing_rounds"],
            offset_range=body["offset_range"],
            fill_range=body["fill_range"],
            elevation_range_deg=body["elevation_range_deg"],
            roll_range_deg=body["roll_range_deg"],
        )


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
        cfg: CameraPositionConfig,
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

    @property
    def transformation_matrix(self) -> npt.NDArray[np.float64]:
        mat = np.eye(4)
        mat[:3, 3] = self.location
        mat[:3, :3] = self.rotation_matrix
        return mat

    @staticmethod
    def _sample_direction(rng: np.random.Generator, cfg: CameraPositionConfig, sample: int) -> npt.NDArray[np.float64]:
        azimuth = ((sample + rng.uniform()) / cfg.azimuths) * 2 * np.pi
        elevation = rng.uniform(np.radians(cfg.elevation_range_deg[0]), np.radians(cfg.elevation_range_deg[1]))
        x = np.cos(elevation) * np.cos(azimuth)
        y = np.cos(elevation) * np.sin(azimuth)
        z = np.sin(elevation)
        return np.array((x, y, z))

    @staticmethod
    def _sample_rotation(
        rng: np.random.Generator, cfg: CameraPositionConfig, direction: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        z_axis = direction / np.linalg.norm(direction)
        up = np.array([0.0, 0.0, 1.0])
        x_axis = np.cross(up, z_axis)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        rotation_matrix = np.column_stack((x_axis, y_axis, z_axis))

        inplane_rot = rng.uniform(np.radians(cfg.roll_range_deg[0]), np.radians(cfg.roll_range_deg[1]))
        c, s = np.cos(inplane_rot), np.sin(inplane_rot)
        roll = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return rotation_matrix @ roll

    @staticmethod
    def _sample_location(
        rng: np.random.Generator,
        cfg: CameraPositionConfig,
        model: ModelOutline,
        fov: tuple[float, float],
        direction: npt.NDArray[np.float64],
        rotation_matrix: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        fill = rng.uniform(cfg.fill_range[0], cfg.fill_range[1])
        offset_x, offset_y = rng.uniform(cfg.offset_range[0], cfg.offset_range[1], 2) * (1 - fill)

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

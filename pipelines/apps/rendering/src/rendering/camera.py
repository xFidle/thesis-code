from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from rendering.config import CameraSamplingConfig
from rendering.model import ModelOutline
from rendering.output import dict_rounding_factory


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
        return asdict(self, dict_factory=dict_rounding_factory)


@dataclass(frozen=True)
class CameraRandomizedParams:
    azimuth_deg: float
    elevation_deg: float
    roll_deg: float
    fill: float
    offset: tuple[float, float]
    fov_deg: tuple[float, float]
    fstop: float

    @classmethod
    def generate_uniformly(
        cls, rng: np.random.Generator, cfg: CameraSamplingConfig, azimuth_bin: int, resolution: tuple[int, int]
    ) -> CameraRandomizedParams:
        azimuth = ((azimuth_bin + rng.uniform()) / cfg.azimuths) * 360
        elevation = cfg.elevation_range_deg.uniform_one(rng)
        roll = cfg.roll_range_deg.uniform_one(rng)
        fill = cfg.fill_range.uniform_one(rng)
        offset_x, offset_y = cfg.offset_range.uniform_many(rng, n=2)
        fov = cfg.fov_range_deg.uniform_one(rng)
        fov_x, fov_y = cls._fov_from_longer_side(fov, resolution)
        fstop = cfg.fstop_range.uniform_one(rng)
        return CameraRandomizedParams(azimuth, elevation, roll, fill, (offset_x, offset_y), (fov_x, fov_y), fstop)

    @property
    def azimuth(self) -> float:
        return math.radians(self.azimuth_deg)

    @property
    def elevation(self) -> float:
        return math.radians(self.elevation_deg)

    @property
    def roll(self) -> float:
        return math.radians(self.roll_deg)

    @property
    def fov(self) -> tuple[float, float]:
        return math.radians(self.fov_deg[0]), math.radians(self.fov_deg[1])

    @property
    def fov_longer_side(self) -> float:
        return max(self.fov)

    @staticmethod
    def _fov_from_longer_side(fov: float, resolution: tuple[int, int]) -> tuple[float, float]:
        width, height = resolution
        ar = min(width, height) / max(width, height)
        fov_short = math.degrees(2 * math.atan(ar * math.tan(math.radians(fov) / 2)))
        return (fov, fov_short) if width >= height else (fov_short, fov)

    def manifest(self) -> dict[str, Any]:
        return asdict(self, dict_factory=dict_rounding_factory)


@dataclass(frozen=True)
class PinholeCamera:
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
        azimuth_bin: int,
        resolution: tuple[int, int],
    ) -> PinholeCamera:
        """Sample a random camera pose within the given azimuth bin that frames the model at the sampled fill and offset."""
        params = CameraRandomizedParams.generate_uniformly(rng, cfg, azimuth_bin, resolution)
        direction = cls._direction(params)
        rotation_matrix = cls._rotation(direction, params)
        location = cls._location(cfg, model, direction, rotation_matrix, params)
        return cls(direction, rotation_matrix, location, params)

    def manifest(self) -> dict[str, Any]:
        return self.params.manifest()

    def heading_frame(self) -> npt.NDArray[np.float64]:
        """Return the ground-plane basis (right, forward) aligned with the camera's horizontal heading."""
        # z coordinate is discarded, we only care about x and y, because z = 0 on plane
        e_v = -self.direction[:2] / np.linalg.norm(self.direction[:2])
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
        # right, up and forward are unit vectors
        fov_x, fov_y = self.params.fov
        tan_x, tan_y = np.tan(fov_x / 2), np.tan(fov_y / 2)
        # 'corners[:, :1]' instead of 'corners[:, 0]' to enable broadcasting
        rays = forward + corners[:, :1] * tan_x * right + corners[:, 1:] * tan_y * up
        # rays are vectors pointing at corners
        # P(t) = location + t * rays (point on plane, intersection between ray and z = 0)
        # (P(t) - plane_point) @ normal = 0
        # (location + t * rays - plane_point) @ normal = 0
        # (location - plane_point) @ normal + (t * rays) @ normal = 0
        # t = (plane_point - location) @ normal / (rays @ normal)
        t_raw = ((plane_point - self.location) @ plane_normal) / (rays @ plane_normal)
        t = np.where(np.isfinite(t_raw) & (t_raw > 0), t_raw, np.nan)
        return self.location + t[:, None] * rays

    def focus_target(self, points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        forward = -self.rotation_matrix[:, 2]
        depth = (points - self.location) @ forward
        near, far = depth.min(), depth.max()
        return self.location + forward * (near + (far - near) / 3)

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
        fov_x, fov_y = self.params.fov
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
        direction: npt.NDArray[np.float64],
        rotation_matrix: npt.NDArray[np.float64],
        params: CameraRandomizedParams,
    ) -> npt.NDArray[np.float64]:
        offset, fill = params.offset, params.fill
        right, up, forward = rotation_matrix[:, 0], rotation_matrix[:, 1], -rotation_matrix[:, 2]
        fov_x, fov_y = params.fov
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
            depth = np.min(z_c)

            dx, dy, dz = (
                right * (middle_x - offset_x) * depth * tan_x,
                up * (middle_y - offset_y) * depth * tan_y,
                forward * (1 - size / fill) * depth,
            )
            location = location + dx + dy + dz

        return location

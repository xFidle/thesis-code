from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from rendering.camera import CameraRandomizedParams, PinholeCamera
from rendering.config import CameraSamplingConfig, Range
from rendering.model import ModelOutline
from tests._types import Triplet

FRAMING_DISTANCE = 5.0
NARROW_FOV = 2 * float(np.arctan(1 / FRAMING_DISTANCE))
NARROW_FOV_DEG = float(np.degrees(NARROW_FOV))
SQUARE = (512, 512)


def cube(low: float = -1.0, high: float = 1.0) -> npt.NDArray[np.float64]:
    return np.array([(x, y, z) for x in (low, high) for y in (low, high) for z in (low, high)], dtype=np.float64)


def outline(low: float = -1.0, high: float = 1.0) -> ModelOutline:
    return ModelOutline.from_points("1", cube(low, high))


def params(
    azimuth: float = 0.0,
    elevation: float = 0.0,
    roll: float = 0.0,
    fill: float = 0.8,
    offset: tuple[float, float] = (0.0, 0.0),
    fov: tuple[float, float] = (NARROW_FOV, NARROW_FOV),
    fstop: float = 8.0,
) -> CameraRandomizedParams:
    return CameraRandomizedParams(
        azimuth_deg=math.degrees(azimuth),
        elevation_deg=math.degrees(elevation),
        roll_deg=math.degrees(roll),
        fill=fill,
        offset=offset,
        fov_deg=(math.degrees(fov[0]), math.degrees(fov[1])),
        fstop=fstop,
    )


def camera(
    location: Triplet = (FRAMING_DISTANCE, 0.0, 0.0),
    params_override: CameraRandomizedParams | None = None,
) -> PinholeCamera:
    sampled = params_override if params_override is not None else params()
    direction = PinholeCamera._direction(sampled)
    return PinholeCamera(
        direction=direction,
        rotation_matrix=PinholeCamera._rotation(direction, sampled),
        location=np.array(location, dtype=np.float64),
        params=sampled,
    )


def position_config(
    azimuths: int = 8,
    framing_rounds: int = 5,
    offset_range: tuple[float, float] = (0.0, 0.0),
    fill_range: tuple[float, float] = (0.8, 0.8),
    elevation_range_deg: tuple[float, float] = (30.0, 30.0),
    roll_range_deg: tuple[float, float] = (0.0, 0.0),
    fov_range_deg: tuple[float, float] = (NARROW_FOV_DEG, NARROW_FOV_DEG),
    fstop_range: tuple[float, float] = (8.0, 8.0),
) -> CameraSamplingConfig:
    return CameraSamplingConfig(
        azimuths=azimuths,
        framing_rounds=framing_rounds,
        offset_range=Range.model_validate(offset_range),
        fill_range=Range.model_validate(fill_range),
        elevation_range_deg=Range.model_validate(elevation_range_deg),
        roll_range_deg=Range.model_validate(roll_range_deg),
        fov_range_deg=Range.model_validate(fov_range_deg),
        fstop_range=Range.model_validate(fstop_range),
    )

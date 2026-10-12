from __future__ import annotations

import tomllib
from enum import StrEnum
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, model_validator

BBox: TypeAlias = tuple[tuple[float, float, float], tuple[float, float, float]]


class Range(BaseModel, frozen=True):
    low: float
    high: float

    @model_validator(mode="before")
    @classmethod
    def _from_pair(cls, data: tuple[float, float]) -> Any:
        low, high = data
        return {"low": low, "high": high}

    def uniform_one(self, rng: np.random.Generator) -> float:
        return rng.uniform(self.low, self.high, 1).item()

    def uniform_many(self, rng: np.random.Generator, n: int) -> npt.NDArray[np.float64]:
        return rng.uniform(self.low, self.high, n)


class Device(StrEnum):
    CPU = "CPU"
    HIP = "HIP"
    CUDA = "CUDA"
    OPTIX = "OPTIX"


class Denoiser(StrEnum):
    INTEL = "INTEL"
    OPTIX = "OPTIX"


class RenderConfig(BaseModel, frozen=True):
    device: Device
    denoiser: Denoiser
    samples: int
    noise_threshold: float


class LightingConfig(BaseModel, frozen=True):
    diffuse_bounces: int
    glossy_bounces: int
    max_bounces: int
    transmission_bounces: int
    transparent_max_bounces: int


class OutputConfig(BaseModel, frozen=True):
    resolution: tuple[int, int]


class CameraSamplingConfig(BaseModel, frozen=True):
    azimuths: int
    framing_rounds: int
    offset_range: Range
    fill_range: Range
    elevation_range_deg: Range
    roll_range_deg: Range
    fov_range_deg: Range
    fstop_range: Range


class PaintSamplingConfig(BaseModel, frozen=True):
    saturation_range: Range
    value_range: Range
    roughness_range: Range


class HDRISamplingConfig(BaseModel, frozen=True):
    strength_range: Range
    rotation_range_deg: Range


class DustSamplingConfig(BaseModel, frozen=True):
    strength_range: Range
    texture_scale_range: Range


class LightSamplingConfig(BaseModel, frozen=True):
    count_range: Range
    azimuth_range_deg: Range
    elevation_range_deg: Range
    distance_range: Range
    intensity_range: Range
    size_range: Range
    temperature_range_k: Range


class FloorMetadata(BaseModel, frozen=True):
    bbox: BBox

    @property
    def bbox_max_dimensions(self) -> float:
        min_corner, max_corner = self.bbox
        min_corner_np, max_corner_np = np.array(min_corner), np.array(max_corner)
        dist = np.linalg.norm(max_corner_np - min_corner_np)
        return dist / np.sqrt(2)


class LightMetadata(BaseModel, frozen=True):
    total_lights: int


class AssetsConfig(BaseModel, frozen=True):
    directory: Path
    floor_metadata: FloorMetadata
    light_metadata: LightMetadata

    @property
    def floor(self) -> Path:
        return self.directory / "models" / "floor.blend"

    @property
    def backdrop(self) -> Path:
        return self.directory / "models" / "backdrop.blend"

    @property
    def hdris(self) -> Path:
        return self.directory / "hdris"

    @property
    def hdris_list(self) -> Path:
        return self.directory / "hdris.txt"

    @property
    def materials(self) -> Path:
        return self.directory / "textures"

    @property
    def materials_list(self) -> Path:
        return self.directory / "textures.txt"


class PipelineConfig(BaseModel, frozen=True):
    images: int
    seed: int
    render: RenderConfig
    lighting: LightingConfig
    output: OutputConfig
    assets: AssetsConfig
    camera_sampling: CameraSamplingConfig
    paint_sampling: PaintSamplingConfig
    hdri_sampling: HDRISamplingConfig
    dust_sampling: DustSamplingConfig
    light_sampling: LightSamplingConfig

    @classmethod
    def load(cls, file: Path) -> PipelineConfig:
        return cls.model_validate(cls.load_raw(file))

    @staticmethod
    def load_raw(file: Path) -> dict[str, Any]:
        with open(file, "rb") as file_handle:
            return tomllib.load(file_handle)["config"]

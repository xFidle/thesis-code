from __future__ import annotations

import tomllib
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, model_validator

ConvertFn: TypeAlias = Callable[[float], float]
BBox: TypeAlias = tuple[tuple[float, float, float], tuple[float, float, float]]


class Range(BaseModel, frozen=True):
    low: float
    high: float

    @model_validator(mode="before")
    @classmethod
    def _from_pair(cls, data: tuple[float, float]) -> Any:
        low, high = data
        return {"low": low, "high": high}

    def _boundaries(self, convert: ConvertFn | None) -> tuple[float, float]:
        return (self.low, self.high) if convert is None else (convert(self.low), convert(self.high))

    def uniform_one(self, rng: np.random.Generator, convert: ConvertFn | None = None) -> float:
        low, high = self._boundaries(convert)
        return rng.uniform(low, high, 1).item()

    def uniform_many(
        self, rng: np.random.Generator, n: int, convert: Callable[[float], float] | None = None
    ) -> npt.NDArray[np.float64]:
        low, high = self._boundaries(convert)
        return rng.uniform(low, high, n)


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


class PaintSamplingConfig(BaseModel, frozen=True):
    saturation_range: Range
    value_range: Range
    roughness_range: Range


class HDRISamplingConfig(BaseModel, frozen=True):
    strength_range: Range
    rotation_range_deg: Range


class FloorMetadata(BaseModel, frozen=True):
    bbox: BBox

    @property
    def bbox_max_dimensions(self) -> float:
        min_corner, max_corner = self.bbox
        min_corner_np, max_corner_np = np.array(min_corner), np.array(max_corner)
        dist = np.linalg.norm(max_corner_np - min_corner_np)
        return dist / np.sqrt(2)


class AssetsConfig(BaseModel, frozen=True):
    directory: Path
    floor_metadata: FloorMetadata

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
    output: OutputConfig
    assets: AssetsConfig
    camera_sampling: CameraSamplingConfig
    paint_sampling: PaintSamplingConfig
    hdri_sampling: HDRISamplingConfig

    @classmethod
    def load(cls, file: Path) -> PipelineConfig:
        return cls.model_validate(cls.load_raw(file))

    @staticmethod
    def load_raw(file: Path) -> dict[str, Any]:
        with open(file, "rb") as file_handle:
            return tomllib.load(file_handle)["config"]

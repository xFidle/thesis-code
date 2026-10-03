from __future__ import annotations

import tomllib
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel

BBox = tuple[tuple[float, float, float], tuple[float, float, float]]


class Device(StrEnum):
    CPU = "CPU"
    HIP = "HIP"
    CUDA = "CUDA"
    OPTIX = "OPTIX"


class Denoiser(StrEnum):
    INTEL = "INTEL"
    OPTIX = "OPTIX"


class Format(StrEnum):
    HDF5 = "hdf"
    PNG = "png"


class RenderPass(StrEnum):
    COLORS = "colors"
    DEPTH = "depth"
    DISTANCE = "distance"
    NORMALS = "normals"


class RenderConfig(BaseModel):
    device: Device
    denoiser: Denoiser
    samples: int
    noise_threshold: float


class OutputConfig(BaseModel):
    format: Format
    passes: list[RenderPass]
    resolution: tuple[int, int]


class CameraPositionConfig(BaseModel):
    azimuths: int
    framing_rounds: int
    offset_range: tuple[float, float]
    fill_range: tuple[float, float]
    elevation_range_deg: tuple[float, float]
    roll_range_deg: tuple[float, float]


class AssetsConfig(BaseModel):
    floor: Path
    floor_bbox: BBox
    backdrop: Path
    hdris: Path


class PipelineConfig(BaseModel):
    images: int
    seed: int
    render: RenderConfig
    output: OutputConfig
    assets: AssetsConfig
    camera_position: CameraPositionConfig

    @classmethod
    def load(cls, file: Path) -> PipelineConfig:
        with open(file, "rb") as file_handle:
            return cls.model_validate(tomllib.load(file_handle)["config"])

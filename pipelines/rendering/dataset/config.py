from __future__ import annotations

import tomllib
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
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


class RenderConfig(BaseModel):
    device: Device
    denoiser: Denoiser
    samples: int
    noise_threshold: float


class OutputConfig(BaseModel):
    resolution: tuple[int, int]


class CameraSamplingConfig(BaseModel):
    azimuths: int
    framing_rounds: int
    offset_range: tuple[float, float]
    fill_range: tuple[float, float]
    elevation_range_deg: tuple[float, float]
    roll_range_deg: tuple[float, float]


class HDRISamplingConfig(BaseModel):
    strength_range: tuple[float, float]
    rotation_range_deg: tuple[float, float]


class PaintSamplingConfig(BaseModel):
    saturation_range: tuple[float, float]
    value_range: tuple[float, float]
    roughness_range: tuple[float, float]


class AssetsMetadata(BaseModel):
    floor_bbox: BBox

    @property
    def floor_bbxox_max_dimensions(self) -> float:
        min_corner, max_corner = self.floor_bbox
        min_corner_np, max_corner_np = np.array(min_corner), np.array(max_corner)
        dist = np.linalg.norm(max_corner_np - min_corner_np)
        return dist / np.sqrt(2)


class AssetsConfig(BaseModel):
    directory: Path
    metadata: AssetsMetadata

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


class PipelineConfig(BaseModel):
    images: int
    seed: int
    render: RenderConfig
    output: OutputConfig
    assets: AssetsConfig
    camera_sampling: CameraSamplingConfig
    hdri_sampling: HDRISamplingConfig
    paint_sampling: PaintSamplingConfig

    @classmethod
    def load(cls, file: Path) -> PipelineConfig:
        return cls.model_validate(cls.load_raw(file))

    @staticmethod
    def load_raw(file: Path) -> dict[str, Any]:
        with open(file, "rb") as file_handle:
            return tomllib.load(file_handle)["config"]

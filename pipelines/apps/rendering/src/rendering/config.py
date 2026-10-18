from __future__ import annotations

import tomllib
from enum import StrEnum
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field, model_validator

BBox: TypeAlias = tuple[tuple[float, float, float], tuple[float, float, float]]


class Range(BaseModel, frozen=True):
    """Simple class represneting range from which data can be uniformly sampled."""

    low: float = Field(description="Lower bound of the range.")
    high: float = Field(description="Upper bound of the range.")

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
    device: Device = Field(
        default=Device.OPTIX,
        description="Cycles compute device used for rendering.",
    )
    denoiser: Denoiser = Field(
        default=Denoiser.OPTIX, description="Denoiser applied to the rendered image to remove remaining Cycles noise."
    )
    samples: int = Field(
        description="Maximum number of Cycles samples per pixel. More samples give less noise but slower renders."
    )
    noise_threshold: float = Field(
        description="Adaptive sampling threshold. Pixels stop sampling once their noise falls below it."
    )


class LightingConfig(BaseModel, frozen=True):
    diffuse_bounces: int = Field(
        description="Maximum number of diffuse light bounces.",
    )
    glossy_bounces: int = Field(
        description="Maximum number of glossy (reflection) light bounces.",
    )
    max_bounces: int = Field(
        description="Maximum total number of light bounces, caps all other bounce limits.",
    )
    transmission_bounces: int = Field(
        description="Maximum number of transmission (refraction) bounces, matters for transparent parts."
    )
    transparent_max_bounces: int = Field(
        description="Maximum number of bounces through transparent (alpha) surfaces.",
    )


class OutputConfig(BaseModel, frozen=True):
    resolution: tuple[int, int] = Field(
        description="Rendered image size in pixels as (width, height).",
    )


class CameraSamplingConfig(BaseModel, frozen=True):
    azimuths: int = Field(
        description="Number of equal azimuth bins around the model. Consecutive images cycle through bins to cover all sides.",
    )
    framing_rounds: int = Field(
        description="Number of iterations refining camera position so the model reaches the sampled fill and offset.",
    )
    offset_range: Range = Field(
        description="Shift of the model from the image center, scaled by the free space left by fill. 0 means centered.",
    )
    fill_range: Range = Field(
        description="Fraction of the image the model's longer screen extent should cover.",
    )
    elevation_range_deg: Range = Field(
        description="Camera elevation above the floor plane in degrees.",
    )
    roll_range_deg: Range = Field(
        description="Camera rotation around its viewing axis in degrees.",
    )
    fov_range_deg: Range = Field(
        description="Camera field of view of the longer image side in degrees. Lower values flatten perspective.",
    )
    fstop_range: Range = Field(
        description="Camera aperture f-stop for depth of field. Lower values give stronger background blur.",
    )


class PaintSamplingConfig(BaseModel, frozen=True):
    saturation_range: Range = Field(
        description="HSV saturation of the backdrop paint color. Hue is sampled from the full circle."
    )
    value_range: Range = Field(
        description="HSV value of the backdrop paint color.",
    )
    roughness_range: Range = Field(
        description="Roughness of the backdrop paint. Low is glossy, high is matte.",
    )


class SurfaceSamplingConfig(BaseModel, frozen=True):
    rotation_range_deg: Range = Field(
        description="Floor texture rotation in degrees, hides repeating texture direction."
    )
    hue_shift_range: Range = Field(
        description="Hue offset added to the floor texture color. 0 keeps the original hue.",
    )
    saturation_range: Range = Field(
        description="Saturation multiplier of the floor texture. 1 keeps the original.",
    )
    value_range: Range = Field(
        description="Value multiplier of the floor texture. 1 keeps the original.",
    )


class HDRISamplingConfig(BaseModel, frozen=True):
    strength_range: Range = Field(
        description="HDRI environment light strength.",
    )
    rotation_range_deg: Range = Field(
        description="HDRI rotation around the vertical axis in degrees.",
    )


class DustSamplingConfig(BaseModel, frozen=True):
    strength_range: Range = Field(
        description="Dust film strength on the model. 0 is clean, 1 is fully covered.",
    )
    texture_scale_range: Range = Field(
        description="Scale of the procedural dust pattern. Smaller values give bigger dust patches.",
    )


class LightSamplingConfig(BaseModel, frozen=True):
    azimuth_range_deg: Range = Field(
        description="Light azimuth around the model in degrees.",
    )
    elevation_range_deg: Range = Field(
        description="Light elevation above the floor plane in degrees.",
    )
    distance_range: Range = Field(
        description="Light distance from the model center, described as multiplicaiton of model radius.",
    )
    intensity_range: Range = Field(
        description="Light intensity at the model center. Energy is scaled by distance so it stays independent of it."
    )
    size_range: Range = Field(
        description="Light source radius described as multiplicaiton of model radius. Larger lights cast softer shadows.",
    )
    temperature_range_k: Range = Field(
        description="Light color temperature in Kelvin. Low is warm orange, high is cool white."
    )


class FloorMetadata(BaseModel, frozen=True):
    bbox: BBox = Field(
        description="Floor mesh bounding box as (min corner, max corner), used to scale the floor under the camera view."
    )

    @property
    def bbox_max_dimensions(self) -> float:
        min_corner, max_corner = self.bbox
        min_corner_np, max_corner_np = np.array(min_corner), np.array(max_corner)
        dist = np.linalg.norm(max_corner_np - min_corner_np)
        return dist / np.sqrt(2)


class LightMetadata(BaseModel, frozen=True):
    total_lights: int = Field(
        description="Number of point lights created in the scene and randomized per render.",
    )


class AssetsConfig(BaseModel, frozen=True):
    directory: Path = Field(
        description="Root directory with models, HDRIs, textures and their TOML lists.",
    )
    floor_metadata: FloorMetadata = Field(
        description="Geometry metadata of the floor model.",
    )
    light_metadata: LightMetadata = Field(
        description="Point lights setup.",
    )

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
        return self.directory / "hdris.toml"

    @property
    def materials(self) -> Path:
        return self.directory / "textures"

    @property
    def materials_list(self) -> Path:
        return self.directory / "textures.toml"


class PipelineConfig(BaseModel, frozen=True):
    images: int = Field(
        description="Number of images rendered per model. Already rendered images are skipped.",
    )
    seed: int = Field(
        description="Seed for all random sampling, makes the dataset reproducible.",
    )
    render: RenderConfig
    lighting: LightingConfig
    output: OutputConfig
    assets: AssetsConfig
    camera_sampling: CameraSamplingConfig
    paint_sampling: PaintSamplingConfig
    surface_sampling: SurfaceSamplingConfig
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

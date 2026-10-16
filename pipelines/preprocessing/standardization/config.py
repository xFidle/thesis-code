from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from preprocessing.standardization.models import BoundingBox, Vec3

# The TOML file names keys in kebab case, fields keep Python names and are filled through aliases
_CONFIG = ConfigDict(frozen=True, populate_by_name=True, extra="forbid")


class StandardizeConfig(BaseModel):
    """Size and placement that every model is normalized to."""

    model_config = _CONFIG

    target_size: float = Field(default=5, gt=0)
    target_location: tuple[float, float, float] = Field(default=(0, 0, 0))
    touch_margin: float = Field(default=0.1, ge=0)
    keep_ratio: float = Field(default=0.5, gt=0, le=1)
    min_up_agreement: float = Field(default=0.5, ge=0, le=1)
    # Set ids (file stems) whose builds keep the orientation they were imported with instead of being rested
    keep_orientation: frozenset[str] = Field(default=frozenset())

    @property
    def eye_location(self) -> Vec3:
        return np.full(3, self.target_size * 2, dtype=np.float64)

    def scaling_factor(self, bbox: BoundingBox) -> float:
        box_size = bbox.longest_dim
        return self.target_size / box_size


class ToolsConfig(BaseModel):
    model_config = _CONFIG

    ldraw_library: str = Field(alias="ldraw-library")
    lxf2ldr: str


class SharedConfig(BaseModel):
    model_config = _CONFIG

    standardize_config: StandardizeConfig = Field(alias="standardization")
    tools_config: ToolsConfig = Field(alias="tools")

    @classmethod
    def load(cls, file: Path) -> SharedConfig:
        with open(file, "rb") as file_handle:
            return cls.model_validate(tomllib.load(file_handle))

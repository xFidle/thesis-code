from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from common.streams import silence

with silence():
    from mathutils import Vector

from preprocessing.standardization.models import BoundingBox

# The TOML file names keys in kebab case, fields keep Python names and are filled through aliases
_CONFIG = ConfigDict(frozen=True, populate_by_name=True, extra="forbid")


class StandardizeConfig(BaseModel):
    """Size and placement that every model is normalized to."""

    model_config = _CONFIG

    target_size: float = Field(default=5, gt=0, alias="target-size")
    target_location: tuple[float, float, float] = Field(default=(0, 0, 0), alias="target-location")

    @property
    def eye_location(self) -> Vector:
        ts = self.target_size * 2
        return Vector((ts, ts, ts))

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

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common.streams import silence

with silence():
    from mathutils import Vector

from renderer.standardization.models import BoundingBox


@dataclass(frozen=True)
class StandardizeConfig:
    """Size and placement that every model is normalized to."""

    target_size: float = 5
    target_location: tuple[float, float, float] = (0, 0, 0)

    @property
    def eye_location(self) -> Vector:
        ts = self.target_size * 2
        return Vector((ts, ts, ts))

    def scaling_factor(self, bbox: BoundingBox) -> float:
        box_size = bbox.longest_dim
        return self.target_size / box_size

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StandardizeConfig:
        return cls(
            target_size=data["target-size"],
            target_location=data["target-location"],
        )


@dataclass(frozen=True)
class ToolsConfig:
    ldraw_library: str
    lxf2ldr: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolsConfig:
        return cls(
            ldraw_library=data["ldraw-library"],
            lxf2ldr=data["lxf2ldr"],
        )


@dataclass(frozen=True)
class SharedConfig:
    standardize_config: StandardizeConfig
    tools_config: ToolsConfig

    @classmethod
    def from_toml(cls, path: Path) -> SharedConfig:
        with open(path, "rb") as file_handle:
            data = tomllib.load(file_handle)
            standardize_config = data["standardization"]
            tools_section = data["tools"]
            return SharedConfig(
                standardize_config=StandardizeConfig.from_dict(standardize_config),
                tools_config=ToolsConfig.from_dict(tools_section),
            )

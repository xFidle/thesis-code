from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from renderer.camera import CameraPositionConfig
from renderer.environment import AssetsConfig


@dataclass(frozen=True)
class PipelineConfig:
    images: int
    seed: int
    assets: AssetsConfig
    camera_position: CameraPositionConfig

    @classmethod
    def load(cls, file: Path) -> PipelineConfig:
        with open(file, "rb") as file_handle:
            content = tomllib.load(file_handle)
            images = content["config"]["images"]
            seed = content["config"]["seed"]
            assets = AssetsConfig.from_dict(content["config"]["assets"])
            camera = CameraPositionConfig.from_dict(content["config"]["camera_position"])
            return PipelineConfig(images, seed, assets, camera)

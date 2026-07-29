from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PreprocessConfig:
    input_dir: Path
    output_dir: Path


@dataclass
@dataclass
class BlenderConfig:
    base_scene: Path
    addons: list[str] = field(default_factory=list)


@dataclass
class Config:
    blender: BlenderConfig
    preprocess: PreprocessConfig

    @classmethod
    def load(cls, config_path: str = "config.toml") -> Config:
        with open(config_path, "rb") as file_handle:
            data = tomllib.load(file_handle)
        blender_data = data["blender"]
        preprocess_data = data["preprocess"]
        return cls(
            blender=BlenderConfig(
                base_scene=Path(blender_data["base_scene"]),
                addons=blender_data["addons"],
            ),
            preprocess=PreprocessConfig(
                input_dir=Path(preprocess_data["input_dir"]),
                output_dir=Path(preprocess_data["output_dir"]),
            ),
        )

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from machine_learning.config import YAMLConfig

type Quantization = Literal["w32a32", "w16a16", "w8a32", "w8a16", "w8a8"]


class DatasetConfig(BaseModel, frozen=True):
    root: Path
    classes: dict[int, str]

    @property
    def holdout(self) -> Path:
        return self.root / "test.txt"

    @property
    def images(self) -> list[Path]:
        return sorted(p for p in (self.root / "images").iterdir() if p.is_file())

    @property
    def labels(self) -> list[Path]:
        return sorted(p for p in (self.root / "labels").iterdir() if p.is_file())


class ModelConfig(BaseModel, frozen=True):
    name: str
    imgsz: int


class ExportSettings(BaseModel, frozen=True):
    quantizations: list[Quantization]


class ExperimentConfig(YAMLConfig, frozen=True):
    seed: int
    model: ModelConfig
    dataset: DatasetConfig

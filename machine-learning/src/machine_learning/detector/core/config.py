from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from machine_learning.config import YAMLConfig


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


class ExperimentConfig(YAMLConfig, frozen=True):
    seed: int
    model: ModelConfig
    dataset: DatasetConfig

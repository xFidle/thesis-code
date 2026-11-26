from __future__ import annotations

from pathlib import Path

from pydantic import Field

from machine_learning.config import YAMLConfig


class DatasetConfig(YAMLConfig, frozen=True):
    dataset_root: Path
    classes: dict[int, str] = Field(default_factory=lambda: {0: "lego_set"})

    @property
    def images(self) -> list[Path]:
        return [p for p in (self.dataset_root / "images").iterdir() if p.is_file()]

    @property
    def labels(self) -> list[Path]:
        return [p for p in (self.dataset_root / "labels").iterdir() if p.is_file()]


class Config(DatasetConfig, frozen=True):
    model: str
    seed: int
    epochs: int
    imgsz: int
    batch: int
    patience: int
    n_folds: int


class BaselineConfig(DatasetConfig, frozen=True):
    model: str
    seed: int
    imgsz: int
    prompts: list[str]

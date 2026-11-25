from pathlib import Path

from machine_learning.config import YAMLConfig


class Config(YAMLConfig, frozen=True):
    model: str
    data: Path
    epochs: int
    imgsz: int
    batch: int
    patience: int
    seed: int

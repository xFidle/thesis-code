from __future__ import annotations

from machine_learning.classifier.core.augmentations import AugmentationsConfig
from machine_learning.classifier.core.dataset import DatasetConfig
from machine_learning.classifier.core.loop import LearningConfig
from machine_learning.classifier.core.model import ModelConfig
from machine_learning.config import YAMLConfig


class Config(YAMLConfig, frozen=True):
    seed: int
    augmentations: AugmentationsConfig
    dataset: DatasetConfig
    learning: LearningConfig
    model: ModelConfig

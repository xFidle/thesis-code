from machine_learning.classifier.augmentations import AugmentationsConfig
from machine_learning.classifier.dataset import DatasetConfig
from machine_learning.classifier.loop import LearningConfig
from machine_learning.classifier.model import ModelConfig
from machine_learning.config import YAMLConfig


class Config(YAMLConfig, frozen=True):
    seed: int
    use_cv: bool
    augmentations: AugmentationsConfig
    dataset: DatasetConfig
    learning: LearningConfig
    model: ModelConfig

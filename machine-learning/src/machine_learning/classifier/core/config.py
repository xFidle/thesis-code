from __future__ import annotations

from typing import Self

from pydantic import Field, model_validator

from machine_learning.classifier.core.augmentations import AugmentationsConfig
from machine_learning.classifier.core.dataset import CrossValidationDataset, EvaluationConfig
from machine_learning.classifier.core.loop import LearningConfig
from machine_learning.classifier.core.model import ModelConfig
from machine_learning.config import YAMLConfig


class Config(YAMLConfig, frozen=True):
    seed: int
    augmentations: AugmentationsConfig
    learning: LearningConfig
    model: ModelConfig
    cv: CrossValidationDataset | None = Field(default=None, alias="cv_dataset")
    evaluation: EvaluationConfig | None = Field(default=None, alias="evaluation_dataset")

    @model_validator(mode="after")
    def check_single_dataset(self) -> Self:
        if (self.cv is None) == (self.evaluation is None):
            raise ValueError("Exactly one of 'cv_dataset' and 'evaluation_dataset' must be set.")
        return self

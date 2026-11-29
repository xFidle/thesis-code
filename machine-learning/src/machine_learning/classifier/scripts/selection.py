from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch

from machine_learning.classifier.core.config import Config
from machine_learning.classifier.core.dataset import CrossValidationDataset, DatasetTransforms
from machine_learning.classifier.core.loop import cross_validation
from machine_learning.classifier.core.metrics import save_cv_results
from machine_learning.classifier.core.model import EmbeddingModel


def selection(
    config_path: Path,
    output: Path,
    log_level: str = "INFO",
    log_file_outputs: list[Path] | None = None,
) -> None:
    cfg = Config.load(config_path)
    rng = np.random.default_rng(seed=cfg.seed)
    _ = torch.manual_seed(cfg.seed)  # pyright: ignore[reportUnknownMemberType]

    transforms = DatasetTransforms.from_config(cfg.augmentations)

    assert cfg.cv is not None, "In `selection` mode `cv_dataset` must be set."
    cv = CrossValidationDataset.create(cfg.cv, transforms, rng)

    model = EmbeddingModel(cfg.model)
    _, cv_metrics = cross_validation(model, cfg.learning, cv, rng)

    output.mkdir(exist_ok=True, parents=True)
    shutil.copy(config_path, output / "config.yaml")
    save_cv_results(output, cv_metrics, cv.classes)

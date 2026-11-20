import shutil
from pathlib import Path

import numpy as np
import torch

from machine_learning.classifier.core.config import Config
from machine_learning.classifier.core.dataset import DatasetsBundle, DatasetTransforms
from machine_learning.classifier.core.loop import cross_validation
from machine_learning.classifier.core.metrics import save_cv_results
from machine_learning.classifier.core.model import EmbeddingModel


def train_model(
    config_path: Path,
    output: Path | None = None,
    log_level: str = "INFO",
    log_file_outputs: list[Path] | None = None,
) -> None:
    cfg = Config.load(config_path)
    rng = np.random.default_rng(seed=cfg.seed)
    _ = torch.manual_seed(cfg.seed)  # pyright: ignore[reportUnknownMemberType]

    transforms = DatasetTransforms.from_config(cfg.augmentations)
    bundle = DatasetsBundle.create(cfg.dataset, transforms, rng)

    model = EmbeddingModel(cfg.model)
    _, cv_metrics = cross_validation(model, cfg.learning, bundle.cv, bundle.classes, rng)

    if output:
        base = output / "selection" / config_path.stem
        base.mkdir(exist_ok=True, parents=True)
        shutil.copy(config_path, base / "config.yaml")
        save_cv_results(base, cv_metrics, bundle.classes)

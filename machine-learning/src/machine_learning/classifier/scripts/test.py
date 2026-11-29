from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from machine_learning.classifier.core.config import Config
from machine_learning.classifier.core.dataset import DatasetTransforms
from machine_learning.classifier.core.loop import EvaluationDataset, final_training
from machine_learning.classifier.core.metrics import best_epochs, save_test_results
from machine_learning.classifier.core.model import EmbeddingModel

logger = logging.getLogger(__name__)


def test(run_dir: Path, output: Path) -> None:
    config_file = run_dir / "config.yaml"
    metrics_file = run_dir / "raw.csv"

    cfg = Config.load(config_file)
    epochs = best_epochs(pd.read_csv(metrics_file))

    rng = np.random.default_rng(seed=cfg.seed)
    _ = torch.manual_seed(cfg.seed)  # pyright: ignore[reportUnknownMemberType]
    transforms = DatasetTransforms.from_config(cfg.augmentations)

    assert cfg.evaluation is not None, "In `eval` mode `evalutaion_dataset` must be set."
    eval = EvaluationDataset.create(cfg.evaluation, transforms, rng)

    model = EmbeddingModel(cfg.model)
    state, metrics = final_training(model, cfg.learning, eval, rng, epochs)

    torch.save(state, output / "model.pt")
    shutil.copy(config_file, output / "config.yaml")
    save_test_results(output, metrics, eval.classes, epochs)

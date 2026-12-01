from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch

from machine_learning.classifier.core.config import Config
from machine_learning.classifier.core.dataset import CrossValidationDataset, DatasetTransforms, EvaluationDataset
from machine_learning.classifier.core.loop import cross_validation, final_training
from machine_learning.classifier.core.metrics import best_epochs, raw_metrics_df, save_cv_results, save_test_results
from machine_learning.classifier.core.model import EmbeddingModel


def test(
    config_path: Path,
    output: Path,
    log_level: str = "INFO",
    log_file_outputs: list[Path] | None = None,
) -> None:
    cfg = Config.load(config_path)
    rng = np.random.default_rng(seed=cfg.seed)
    _ = torch.manual_seed(cfg.seed)  # pyright: ignore[reportUnknownMemberType]

    transforms = DatasetTransforms.from_config(cfg.augmentations)

    assert cfg.cv is not None, "In `test` mode `cv_dataset` must be set."
    assert cfg.evaluation is not None, "In `test` mode `evaluation_dataset` must be set."
    cv = CrossValidationDataset.create(cfg.cv, transforms, rng)
    evaluation = EvaluationDataset.create(cfg.evaluation, transforms, rng)

    model = EmbeddingModel(cfg.model)
    _, cv_metrics = cross_validation(model, cfg.learning, cv, rng)
    epochs = best_epochs(raw_metrics_df(cv_metrics))
    state, test_metrics = final_training(model, cfg.learning, evaluation, rng, epochs)

    model.head.load_state_dict(state)
    model.eval()

    pixels, _ = evaluation.dataset.test[0]
    pixels = pixels.unsqueeze(0).to(next(model.parameters()).device)
    torch.onnx.export(  # pyright: ignore[reportUnknownMemberType]
        model,
        (pixels,),
        output / "model.onnx",
        input_names=["pixels"],
        output_names=["embedding"],
        dynamic_axes={"pixels": {0: "batch"}, "embedding": {0: "batch"}},
    )

    shutil.copy(config_path, output / "config.yaml")
    (output / "cv").mkdir(exist_ok=True)
    (output / "test").mkdir(exist_ok=True)
    save_cv_results(output / "cv", cv_metrics, cv.classes)
    save_test_results(output / "test", test_metrics, evaluation.classes, epochs)

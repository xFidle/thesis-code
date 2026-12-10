from __future__ import annotations

import logging
import shutil
from pathlib import Path
from statistics import median

from pydantic import BaseModel
from ultralytics import YOLO

from machine_learning.detector.core.config import ExperimentConfig, ExportSettings
from machine_learning.detector.core.dataset import Holdout, YOLODataset
from machine_learning.detector.core.export import export_litert
from machine_learning.detector.core.metrics import best_epoch

logger = logging.getLogger(__name__)


class TrainSettings(BaseModel, frozen=True):
    selection: Path
    batch: int


def _selection_epochs(selection: Path) -> int:
    results = sorted(selection.glob("fold_*/results.csv"))
    assert results, f"No fold results found in selection run {selection}."
    epochs = [best_epoch(r) for r in results]
    epochs_median = max(1, round(median(epochs)))
    logger.info(f"Best epochs per fold in {selection}: {epochs}, training for {epochs_median} epochs.")
    return epochs_median


class FinalConfig(ExperimentConfig, frozen=True):
    train: TrainSettings
    export: ExportSettings


def test(config_path: Path, output: Path) -> None:
    cfg = FinalConfig.load(config_path)
    holdout = Holdout.load(cfg.dataset.holdout, cfg.dataset.root, cfg.dataset.images)
    # In training validation is turned out, but YOLO requires validation to be set for final evaluation.
    data = YOLODataset.create(
        cfg.dataset.root,
        cfg.dataset.classes,
        output,
        train=holdout.dev,
        val=holdout.dev,
        test=holdout.test,
    )

    model = YOLO(cfg.model.name)
    model.train(
        data=data,
        seed=cfg.seed,
        imgsz=cfg.model.imgsz,
        epochs=_selection_epochs(cfg.train.selection),
        batch=cfg.train.batch,
        val=False,
        save_dir=output,
        exist_ok=True,
    )

    export_litert(model, cfg.model.name, cfg.model.imgsz, cfg.export.quantizations, data, output / "models")
    shutil.copy(config_path, output / "config.yaml")

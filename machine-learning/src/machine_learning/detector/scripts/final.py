from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

from pydantic import BaseModel
from ultralytics import YOLO

from machine_learning.detector.core.config import ExperimentConfig
from machine_learning.detector.core.dataset import Holdout, YOLODataset

logger = logging.getLogger(__name__)


class ExportSettings(BaseModel, frozen=True):
    formats: list[str]
    quantizations: list[str]


class TrainSettings(BaseModel, frozen=True):
    epochs: int
    batch: int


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
        epochs=cfg.train.epochs,
        batch=cfg.train.batch,
        val=False,
        save_dir=output,
        exist_ok=True,
    )

    models_dir = output / "models"
    models_dir.mkdir(exist_ok=True, parents=True)
    for format in cfg.export.formats:
        for q in cfg.export.quantizations:
            try:
                exported = model.export(
                    format=format,
                    imgsz=cfg.model.imgsz,
                    quantize=int(q),
                    data=data if int(q) == 8 else None,
                    batch=1,
                    dynamic=False,
                    nms=False,
                )
            except AssertionError as e:
                logger.warning(f"Skipping export format={format} quantize={q}: {e}")
                continue
            _, ext = os.path.splitext(exported)
            shutil.move(exported, models_dir / f"{cfg.model.name}_{q}{ext}")
    shutil.copy(config_path, output / "config.yaml")

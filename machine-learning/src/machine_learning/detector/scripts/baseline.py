from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

from pydantic import BaseModel
from ultralytics import YOLOWorld

from machine_learning.detector.core.config import ExperimentConfig
from machine_learning.detector.core.dataset import Holdout, YOLODataset

logger = logging.getLogger(__name__)


class ExportSettings(BaseModel, frozen=True):
    formats: list[str]
    quantizations: list[str]


class BaselineSettings(BaseModel, frozen=True):
    prompts: list[str]


class BaselineConfig(ExperimentConfig, frozen=True):
    baseline: BaselineSettings
    export: ExportSettings


def baseline(config_path: Path, output: Path) -> None:
    cfg = BaselineConfig.load(config_path)
    holdout = Holdout.load(cfg.dataset.holdout, cfg.dataset.root, cfg.dataset.images)
    # Only INT8 calibration reads this, from the val split: use all dev images, never test ones.
    data = YOLODataset.create(
        cfg.dataset.root,
        cfg.dataset.classes,
        output,
        train=holdout.dev,
        val=holdout.dev,
        test=holdout.test,
    )

    model = YOLOWorld(cfg.model.name)
    model.set_classes(cfg.baseline.prompts)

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

from __future__ import annotations

import shutil
from pathlib import Path

from pydantic import BaseModel
from ultralytics import YOLOWorld

from machine_learning.detector.core.config import ExperimentConfig, ExportSettings
from machine_learning.detector.core.dataset import Holdout, YOLODataset
from machine_learning.detector.core.export import export_litert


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

    export_litert(model, cfg.model.name, cfg.model.imgsz, cfg.export.quantizations, data, output / "models")
    shutil.copy(config_path, output / "config.yaml")

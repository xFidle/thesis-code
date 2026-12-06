from __future__ import annotations

import shutil
from pathlib import Path

from ultralytics import YOLOWorld

from machine_learning.detector.core.config import BaselineConfig
from machine_learning.detector.core.dataset import Holdout, YOLODataset


def baseline(config_path: Path, output: Path) -> None:
    cfg = BaselineConfig.load(config_path)
    holdout = Holdout.load(cfg.holdout, cfg.dataset_root, cfg.images)
    data = YOLODataset.create(cfg.dataset_root, cfg.classes, output, test=holdout.test)

    model = YOLOWorld(cfg.model)
    model.set_classes(cfg.prompts)
    model.val(  # pyright: ignore[reportUnknownMemberType]
        data=data,
        imgsz=cfg.imgsz,
        single_cls=True,
        split="test",
        project=str(output.resolve()),
        exist_ok=True,
    )
    shutil.copy(config_path, output / "config.yaml")

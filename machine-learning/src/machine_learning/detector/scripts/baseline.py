from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from ultralytics import YOLOWorld

from machine_learning.detector.core.config import BaselineConfig
from machine_learning.detector.core.dataset import Splits, YOLODataset


def baseline(config_path: Path, output: Path) -> None:
    cfg = BaselineConfig.load(config_path)
    rng = np.random.default_rng(seed=cfg.seed)

    splits = Splits.random(len(cfg.images), rng, extract_test=True)
    data = YOLODataset.from_split(cfg.dataset_root, cfg.images, splits, cfg.classes, output)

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

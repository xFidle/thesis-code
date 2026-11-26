from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from machine_learning.detector.core.config import Config
from machine_learning.detector.core.dataset import Splits, YOLODataset


def test(run_dir: Path, output: Path) -> None:
    config_file = run_dir / "config.yaml"
    cfg = Config.load(config_file)
    rng = np.random.default_rng(seed=cfg.seed)

    splits = Splits.random(len(cfg.images), rng, extract_test=True)
    data = YOLODataset.from_split(cfg.dataset_root, cfg.images, splits, cfg.classes, output)

    model = YOLO(cfg.model)
    model.train(  # pyright: ignore[reportUnknownMemberType]
        data=data,
        epochs=cfg.epochs,
        imgsz=cfg.imgsz,
        batch=cfg.batch,
        patience=cfg.patience,
        seed=cfg.seed,
        project=str(output.resolve()),
        exist_ok=True,
    )
    model.val(  # pyright: ignore[reportUnknownMemberType]
        data=data,
        split="test",
        project=str(output.resolve()),
        exist_ok=True,
    )
    shutil.copy(config_file, output / "config.yaml")

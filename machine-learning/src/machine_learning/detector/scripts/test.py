from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from machine_learning.detector.core.config import Config
from machine_learning.detector.core.dataset import Holdout, YOLODataset


def test(run_dir: Path, output: Path) -> None:
    config_file = run_dir / "config.yaml"
    cfg = Config.load(config_file)
    rng = np.random.default_rng(seed=cfg.seed)

    holdout = Holdout.load(cfg.holdout, cfg.dataset_root, cfg.images)
    train, val = holdout.split_train_val(rng)
    data = YOLODataset.create(cfg.dataset_root, cfg.classes, output, train=train, val=val, test=holdout.test)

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
    exported = model.export(
        format="onnx",
        imgsz=cfg.imgsz,
        batch=1,
        simplify=True,
        dynamic=False,
        nms=False,
    )
    shutil.copy(config_file, output / "config.yaml")
    shutil.move(exported, output / "model.onnx")

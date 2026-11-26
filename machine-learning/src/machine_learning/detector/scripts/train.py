from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold
from ultralytics import YOLO

from machine_learning.detector.core.config import Config
from machine_learning.detector.core.dataset import Splits, YOLODataset
from machine_learning.detector.core.metrics import AggregatedMetrics, Metrics


def train(config_path: Path, output: Path) -> None:
    cfg = Config.load(config_path)
    kfold = KFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)

    folds: list[Metrics] = []
    for k, (train_idx, val_idx) in enumerate(kfold.split(np.arange(len(cfg.images))), start=1):
        name = f"fold_{k}"
        splits = Splits(train_idx=train_idx.tolist(), val_idx=val_idx.tolist(), test_idx=None)
        data = YOLODataset.from_split(cfg.dataset_root, cfg.images, splits, cfg.classes, output)
        model = YOLO(cfg.model)
        metrics = model.train(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            data=data,
            epochs=cfg.epochs,
            imgsz=cfg.imgsz,
            batch=cfg.batch,
            patience=cfg.patience,
            seed=cfg.seed,
            project=str(output.resolve()),
            name=name,
            exist_ok=True,
        )
        folds.append(Metrics.from_results(metrics.results_dict, model.trainer.stopper.best_epoch))  # pyright: ignore[reportOptionalMemberAccess, reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownArgumentType]

    shutil.copy(config_path, output / "config.yaml")
    AggregatedMetrics.from_folds(folds).save(output / "aggregated.csv")

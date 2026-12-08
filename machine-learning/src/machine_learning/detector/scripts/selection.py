from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, cast

import numpy as np
from pydantic import BaseModel
from sklearn.model_selection import KFold
from ultralytics import YOLO

from machine_learning.detector.core.config import ExperimentConfig
from machine_learning.detector.core.dataset import Holdout, YOLODataset
from machine_learning.detector.core.metrics import AggregatedMetrics, Metrics


class TrainSettings(BaseModel, frozen=True):
    epochs: int
    patience: int
    batch: int
    n_folds: int


class SelectionConfig(ExperimentConfig, frozen=True):
    train: TrainSettings


def selection(config_path: Path, output: Path) -> None:
    cfg = SelectionConfig.load(config_path)
    kfold = KFold(n_splits=cfg.train.n_folds, shuffle=True, random_state=cfg.seed)
    holdout = Holdout.load(cfg.dataset.holdout, cfg.dataset.root, cfg.dataset.images)

    folds: list[Metrics] = []
    for k, (train_idx, val_idx) in enumerate(kfold.split(np.arange(len(holdout.dev))), start=1):
        name = f"fold_{k}"
        data = YOLODataset.create(
            cfg.dataset.root,
            cfg.dataset.classes,
            output / name,
            train=[holdout.dev[i] for i in train_idx],
            val=[holdout.dev[i] for i in val_idx],
        )
        model = YOLO(cfg.model.name)
        metrics: Any = model.train(
            data=data,
            epochs=cfg.train.epochs,
            imgsz=cfg.model.imgsz,
            batch=cfg.train.batch,
            patience=cfg.train.patience,
            seed=cfg.seed,
            save_dir=output / name,
            exist_ok=True,
        )
        folds.append(Metrics.from_results(cast(dict[str, float], metrics.results_dict)))

    shutil.copy(config_path, output / "config.yaml")
    AggregatedMetrics.from_folds(folds).save(output / "aggregated.csv")

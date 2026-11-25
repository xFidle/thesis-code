import shutil
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold
from ultralytics import YOLO

from machine_learning.detector.core.config import Config
from machine_learning.detector.core.dataset import YOLODataset
from machine_learning.detector.core.metrics import AggregatedMetrics, Metrics


def train(config_path: Path, output: Path) -> None:
    cfg = Config.load(config_path)
    dataset = YOLODataset.load(cfg.data)
    kfold = KFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)
    folds: list[Metrics] = []
    for k, (train_idx, val_idx) in enumerate(kfold.split(np.arange(len(dataset.images))), start=1):
        name = f"fold_{k}"
        split = dataset.create_split(train_idx.tolist(), val_idx.tolist(), output / name)
        model = YOLO(cfg.model)
        metrics = model.train(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            data=str(split.path),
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

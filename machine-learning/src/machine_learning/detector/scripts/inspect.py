from __future__ import annotations

from pathlib import Path
from typing import cast

import cv2
import numpy as np
import torch
from sklearn.model_selection import KFold
from ultralytics import YOLO
from ultralytics.engine.results import Results

from machine_learning.detector.core.dataset import Holdout
from machine_learning.detector.scripts.selection import SelectionConfig

GREEN = (0, 200, 0)
RED = (0, 0, 230)


def _ground_truth(label: Path, height: int, width: int) -> np.ndarray:
    text = label.read_text(encoding="utf-8") if label.exists() else ""
    rows = np.array(text.split(), dtype=np.float32).reshape(-1, 5)
    xc, yc, w, h = rows[:, 1] * width, rows[:, 2] * height, rows[:, 3] * width, rows[:, 4] * height
    return np.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], axis=1)


def _draw(canvas: np.ndarray, boxes: np.ndarray, color: tuple[int, int, int], labels: list[str] | None = None) -> None:
    thickness = max(2, round(max(canvas.shape[:2]) / 400))
    for i, box in enumerate(boxes.astype(int).tolist()):
        x1, y1, x2, y2 = box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        if labels:
            origin = (x1, max(y1 - thickness, 15))
            cv2.putText(canvas, labels[i], origin, cv2.FONT_HERSHEY_SIMPLEX, thickness / 3, color, thickness)


def inspect(selection_dir: Path, output: Path, conf: float) -> None:
    cfg = SelectionConfig.load(selection_dir / "config.yaml")
    holdout = Holdout.load(cfg.dataset.holdout, cfg.dataset.root, cfg.dataset.images)
    kfold = KFold(n_splits=cfg.train.n_folds, shuffle=True, random_state=cfg.seed)
    splits = list(kfold.split(np.arange(len(holdout.dev))))

    for fold_dir in sorted(selection_dir.glob("fold_*")):
        k = int(fold_dir.name.rsplit("_", 1)[1])
        val_idx: list[int] = splits[k - 1][1].tolist()
        val = [holdout.dev[i] for i in val_idx]
        fold_output = output / fold_dir.name / "inspect"
        fold_output.mkdir(parents=True, exist_ok=True)

        model = YOLO(fold_dir / "weights" / "best.pt")
        for image in val:
            result = cast(list[Results], model.predict(image, imgsz=cfg.model.imgsz, conf=conf, verbose=False))[0]
            assert result.boxes is not None, "Detection model should always return boxes."
            height, width = cast(tuple[int, int], result.orig_shape)
            canvas = result.orig_img.copy()
            boxes = cast(torch.Tensor, result.boxes.xyxy).cpu().numpy()
            scores = cast(list[float], cast(torch.Tensor, result.boxes.conf).cpu().tolist())
            _draw(canvas, _ground_truth(cfg.dataset.root / "labels" / f"{image.stem}.txt", height, width), GREEN)
            _draw(canvas, boxes, RED, [f"{s:.2f}" for s in scores])
            cv2.imwrite(str(fold_output / image.name), canvas)

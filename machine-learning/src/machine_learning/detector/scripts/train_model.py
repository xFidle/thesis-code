import shutil
from pathlib import Path

from ultralytics import YOLO

from machine_learning.detector.core.config import Config


def train_model(config_path: Path, output: Path) -> None:
    cfg = Config.load(config_path)
    model = YOLO(cfg.model)
    model.train(  # pyright: ignore[reportUnknownMemberType]
        data=cfg.data,
        epochs=cfg.epochs,
        imgsz=cfg.imgsz,
        batch=cfg.batch,
        seed=cfg.seed,
        project=output,
        name=output.name,
        exist_ok=True,
    )
    model.val(data=cfg.data, split="test", project=output, name="test", exist_ok=True)  # pyright: ignore[reportUnknownMemberType]
    shutil.copy(config_path, output / "config.yaml")

import shutil
from pathlib import Path

from ultralytics import YOLOWorld

from machine_learning.detector.core.config import BaselineConfig


def baseline(config_path: Path, output: Path) -> None:
    cfg = BaselineConfig.load(config_path)
    model = YOLOWorld(cfg.model)
    model.set_classes(cfg.prompts)
    model.val(  # pyright: ignore[reportUnknownMemberType]
        data=str(cfg.data),
        imgsz=cfg.imgsz,
        single_cls=True,
        split="test",
        project=str(output.resolve()),
        exist_ok=True,
    )
    shutil.copy(config_path, output / "config.yaml")

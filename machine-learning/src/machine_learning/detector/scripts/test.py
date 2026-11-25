import shutil
from pathlib import Path

from ultralytics import YOLO

from machine_learning.detector.core.config import Config
from machine_learning.detector.core.dataset import YOLODataset
from machine_learning.detector.core.metrics import AggregatedMetrics


def test(run_dir: Path, output: Path) -> None:
    config_file = run_dir / "config.yaml"
    cfg = Config.load(config_file)
    epochs = round(AggregatedMetrics.load(run_dir / "aggregated.csv").median.epoch)

    YOLODataset.load(cfg.data).create_final(output)
    data = str(output / "data.yaml")
    model = YOLO(cfg.model)
    model.train(  # pyright: ignore[reportUnknownMemberType]
        data=data,
        epochs=epochs,
        imgsz=cfg.imgsz,
        batch=cfg.batch,
        seed=cfg.seed,
        project=str(output.resolve()),
        val=False,
        exist_ok=True,
    )
    model.val(  # pyright: ignore[reportUnknownMemberType]
        data=data,
        split="test",
        project=str(output.resolve()),
        exist_ok=True,
    )
    shutil.copy(config_file, output / "config.yaml")

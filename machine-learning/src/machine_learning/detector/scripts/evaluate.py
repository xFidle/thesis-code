from __future__ import annotations

from pathlib import Path
from typing import cast

from ultralytics import YOLO

from machine_learning.detector.core.config import ExperimentConfig
from machine_learning.detector.core.metrics import QualityMetrics, SpeedMetrics


def evaluate(run_dir: Path, output: Path, suffixes: list[str]) -> None:
    cfg = ExperimentConfig.load(run_dir / "config.yaml")
    # Reuse the run's dataset file, so evaluation uses exactly the test split the run was made with.
    data = run_dir / "data.yaml"

    models = sorted(p for p in (run_dir / "models").iterdir() if p.is_file() and p.suffix in suffixes)
    for model_path in models:
        model_output = output / model_path.stem
        model = YOLO(str(model_path), task="detect")
        # Batch of one image gives per-image latency, same as in YOLO benchmark. Desktop CPU only serves as a speed
        # proxy, as LiteRT runs on the same XNNPACK kernels as on Android CPUs.
        results = model.val(
            data=data,
            split="test",
            imgsz=cfg.model.imgsz,
            batch=1,
            device="cpu",
            single_cls=True,
            save_dir=model_output,
            name=model_path.name,
            exist_ok=True,
        )
        quality = QualityMetrics.from_results(model_path, cast(dict[str, float], results.results_dict))
        speed = SpeedMetrics.from_results(model_path, cast(dict[str, float], results.speed))
        quality.save(model_output / "quality.csv")
        speed.save(model_output / "speed.csv")

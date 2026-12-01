from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import onnxruntime as ort  # pyright: ignore[reportMissingTypeStubs]
import pandas as pd
import torch

from machine_learning.classifier.core.augmentations import eval_tf
from machine_learning.classifier.core.backbone import TimingsMS
from machine_learning.classifier.core.config import Config
from machine_learning.classifier.core.dataset import load_rgb
from machine_learning.classifier.core.model import EmbeddingModel


def _cpu(model: EmbeddingModel, pixels: torch.Tensor) -> Callable[[torch.Tensor], Any]:
    with TemporaryDirectory() as tmpdir:
        output = Path(tmpdir) / "model.onnx"
        torch.onnx.export(model, (pixels,), output, input_names=["pixels"], output_names=["embedding"])  # pyright: ignore[reportUnknownMemberType]
        session = ort.InferenceSession(output, providers=["CPUExecutionProvider"])

    def run(x: torch.Tensor) -> Any:
        return session.run(None, {"pixels": pixels.numpy()})  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]

    return run


def _cuda(model: EmbeddingModel) -> Callable[[torch.Tensor], Any]:
    def run(x: torch.Tensor) -> Any:
        with torch.inference_mode():
            return model(x)

    return run


@torch.inference_mode()
def benchmark(
    image: Path,
    config_path: Path,
    output: Path,
    warmup: int = 10,
    iterations: int = 25,
) -> None:
    cfg = Config.load(config_path)
    transform = eval_tf(cfg.augmentations.transformation)

    timings: dict[str, dict[str, float]] = {}
    for device in ("cpu", "cuda"):
        model = EmbeddingModel(cfg.model).to(device).eval()
        pixels = transform(image=load_rgb(image))["image"].unsqueeze(0).to(device)
        fn = _cpu(model, pixels) if device == "cpu" else _cuda(model)
        timings[device] = asdict(TimingsMS.measure(fn, pixels, warmup, iterations))

    df = pd.DataFrame.from_dict(timings, orient="index").round(4).rename_axis("device").reset_index()
    df.to_csv(output / "timings.csv", index=False)

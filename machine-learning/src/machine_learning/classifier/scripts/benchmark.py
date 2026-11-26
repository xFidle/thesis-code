from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from machine_learning.classifier.core.augmentations import eval_tf
from machine_learning.classifier.core.backbone import TimingsMS
from machine_learning.classifier.core.config import Config
from machine_learning.classifier.core.dataset import load_rgb
from machine_learning.classifier.core.model import EmbeddingModel
from machine_learning.config import DEVICE


def benchmark(
    image: Path,
    config_path: Path,
    output: Path,
    warmup: int = 20,
    iterations: int = 200,
) -> None:
    cfg = Config.load(config_path)
    transform = eval_tf(cfg.augmentations.transformation)
    model = EmbeddingModel(cfg.model).to(DEVICE).eval()
    pixels = transform(image=load_rgb(image))["image"].unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        df = pd.DataFrame.from_dict(
            {
                "backbone": TimingsMS.measure(model.backbone, pixels, warmup, iterations),
                "model": TimingsMS.measure(model, pixels, warmup, iterations),
            },
            orient="index",
        )

    df.rename_axis("stage").reset_index().to_csv(output / "timings.csv", index=False)

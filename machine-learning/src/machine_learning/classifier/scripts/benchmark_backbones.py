from pathlib import Path

import pandas as pd
import torch

from machine_learning.classifier.core.augmentations import eval_tf
from machine_learning.classifier.core.backbone import build_backbone
from machine_learning.classifier.core.config import Config
from machine_learning.classifier.core.dataset import load_rgb

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def benchmark_backbone(
    image: Path,
    config_path: Path,
    output: Path,
    warmup: int = 20,
    iterations: int = 200,
) -> None:
    cfg = Config.load(config_path)
    transform = eval_tf(cfg.augmentations.transformation)
    backbone = build_backbone(cfg.model.backbone).to(DEVICE).eval()
    pixels = transform(image=load_rgb(image))["image"].unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        df = pd.DataFrame.from_dict(
            {
                "backbone": backbone.timings(pixels, warmup, iterations),
            },
            orient="index",
        )

    base = output / "benchmark"
    base.mkdir(exist_ok=True, parents=True)
    df.rename_axis("stage").reset_index().to_csv(base / f"{cfg.model.backbone.checkpoint.replace('/', '-')}.csv", index=False)

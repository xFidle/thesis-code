import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from machine_learning.classifier.core.augmentations import eval_tf
from machine_learning.classifier.core.backbone import build_backbone
from machine_learning.classifier.core.config import Config
from machine_learning.classifier.core.dataset import load_rgb

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _timings(step: Callable[[], object], warmup: int, iterations: int) -> dict[str, float]:
    for _ in range(warmup):
        step()
    times: list[float] = []
    for _ in range(iterations):
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        step()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    ms = np.asarray(times)
    return {
        "median_ms": float(np.median(ms)),
        "p95_ms": float(np.percentile(ms, 95)),
        "mean_ms": float(ms.mean()),
        "std_ms": float(ms.std(ddof=1)),
    }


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
                "preprocessing": _timings(
                    lambda: transform(image=load_rgb(image)),
                    warmup,
                    iterations,
                ),
                "backbone": _timings(
                    lambda: backbone(pixels),
                    warmup,
                    iterations,
                ),
                "end_to_end": _timings(
                    lambda: backbone(transform(image=load_rgb(image))["image"].unsqueeze(0).to(DEVICE)),
                    warmup,
                    iterations,
                ),
            },
            orient="index",
        )

    base = output / "benchmark"
    base.mkdir(exist_ok=True, parents=True)
    df.rename_axis("stage").reset_index().to_csv(base / f"{cfg.model.backbone.checkpoint.replace('/', '-')}.csv", index=False)

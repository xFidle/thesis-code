import json
import os
import shutil
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
import typer
from transformers.utils.logging import disable_progress_bar

from machine_learning.classifier.config import Config
from machine_learning.classifier.dataset import DatasetsBundle, DatasetTranforms
from machine_learning.classifier.loop import ModelState, best_epochs, cross_validation, final_training
from machine_learning.classifier.metrics import AccumulatedMetrics, details_dict, scores_df
from machine_learning.classifier.model import EmbeddingModel
from machine_learning.config import setup_root_logger

app = typer.Typer(
    name="Train classifier model",
    help="Run training loop over classifier model, use parameters defined in config file.",
)

ConfigPath = Annotated[
    Path,
    typer.Option(
        "--config",
        "-c",
        help="File holding the YAML config providing experiment's parameters.",
        exists=True,
        dir_okay=False,
        file_okay=True,
    ),
]
Output = Annotated[
    Path | None,
    typer.Option(
        "--output",
        "-ou",
        help="Path where accumulated metrics as csv and final model should be stored.",
    ),
]
LogLevel = Annotated[
    str,
    typer.Option(
        "--log-level",
        "-ll",
        help="Logging level.",
    ),
]
LogFileOutputs = Annotated[
    list[Path] | None,
    typer.Option(
        "--log-file-handlers",
        "-lf",
        help="File logging handlers.",
    ),
]


def _setup_amd_gpu() -> None:
    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"


def _setup_transformers() -> None:
    disable_progress_bar()


@app.command()
def main(
    config_path: ConfigPath = Path("configs/defaults.yaml"),
    output: Output = None,
    log_level: LogLevel = "INFO",
    log_file_outputs: LogFileOutputs = None,
) -> None:
    _setup_amd_gpu()
    _setup_transformers()
    setup_root_logger(log_level, log_file_outputs)
    cfg = Config.load(config_path)
    rng = np.random.default_rng(seed=cfg.seed)
    _ = torch.manual_seed(cfg.seed)  # pyright: ignore[reportUnknownMemberType]

    transforms = DatasetTranforms.from_config(cfg.augmentations)
    bundle = DatasetsBundle.create(cfg.dataset, transforms, rng)

    model = EmbeddingModel(cfg.model)
    folds = bundle.cv if cfg.use_cv else bundle.cv[:1]
    cv_models, cv_metrics = cross_validation(cfg.learning, model, folds, bundle.classes, rng)

    final_model: ModelState | None = None
    final_metrics: tuple[int, AccumulatedMetrics] | None = None
    if cfg.use_cv:
        epochs = best_epochs(cv_metrics)
        final_model, test_metrics = final_training(cfg.learning, model, bundle.final, bundle.classes, rng, epochs)
        final_metrics = (epochs, test_metrics)

    if output:
        base = output / f"{config_path.stem}"
        base.mkdir(exist_ok=True, parents=True)
        scores_df(cv_metrics, final_metrics).to_csv(base / "metrics.csv", index=False)
        with (base / "details.json").open("w", encoding="utf-8") as f:
            json.dump(details_dict(cv_metrics, final_metrics, bundle.classes), f, indent=2)
        torch.save(final_model or cv_models[1], base / "model.pt")
        shutil.copy(config_path, base / "config.yaml")


if __name__ == "__main__":
    app()

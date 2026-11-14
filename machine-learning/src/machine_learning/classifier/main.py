import os
import shutil
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
import typer
from transformers.utils.logging import disable_progress_bar

from machine_learning.classifier.augmentations import AugmentationsConfig, eval_tf, real_tf, rendered_tf
from machine_learning.classifier.dataset import DatasetConfig, DatasetsBundle, DatasetTranforms
from machine_learning.classifier.loop import LearningConfig, best_epochs, cross_validation, final_training
from machine_learning.classifier.metrics import metrics_as_csv
from machine_learning.classifier.model import EmbeddingModel, ModelConfig
from machine_learning.config import YAMLConfig, setup_root_logger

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
Seed = Annotated[
    int,
    typer.Option(
        "--seed",
        "-s",
        help="Seed used to create numpy random number generator used across application.",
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


class Config(YAMLConfig, frozen=True):
    augmentations: AugmentationsConfig
    dataset: DatasetConfig
    learning: LearningConfig
    model: ModelConfig


@app.command()
def main(
    config_path: ConfigPath = Path("configs/defaults.yaml"),
    seed: Seed = 67,
    output: Output = None,
    log_level: LogLevel = "INFO",
    log_file_outputs: LogFileOutputs = None,
):
    _setup_amd_gpu()
    _setup_transformers()
    setup_root_logger(log_level, log_file_outputs)
    cfg = Config.load(config_path)
    rng = np.random.default_rng(seed=seed)
    _ = torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]

    transforms = DatasetTranforms(
        real=real_tf(cfg.augmentations.transformation, cfg.augmentations.real),
        rendered=rendered_tf(cfg.augmentations.transformation, cfg.augmentations.rendered),
        eval=eval_tf(cfg.augmentations.transformation),
    )
    bundle = DatasetsBundle.create(cfg.dataset, transforms, rng)

    model = EmbeddingModel(cfg.model)
    metrics = cross_validation(cfg.learning, model, bundle.cv, bundle.classes, rng)
    epochs = best_epochs(metrics)
    final_metrics = final_training(cfg.learning, model, bundle.final, bundle.classes, rng, epochs)

    if output:
        output.mkdir(exist_ok=True, parents=True)
        base = f"{config_path.stem}-{seed}"
        for i, fold_metrics in metrics.items():
            metrics_as_csv(fold_metrics).to_csv(output / f"{base}_f{i}.csv")
        final_metrics.to_df().to_csv(output / f"{base}_final.csv")
        torch.save(model.head.state_dict() if cfg.model.freeze_backbone else model.state_dict(), output / f"{base}_model.pt")
        shutil.copy(config_path, output / f"{base}.yaml")


if __name__ == "__main__":
    app()

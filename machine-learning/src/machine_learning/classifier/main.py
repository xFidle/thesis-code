import logging
import os
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import torch
import typer
from huggingface_hub.utils.tqdm import disable_progress_bars

from machine_learning.classifier.augmentations import AugmentationsConfig, eval_tf, real_tf, rendered_tf
from machine_learning.classifier.config import LoggerConfig, setup_root_logger
from machine_learning.classifier.dataset import DatasetConfig, DatasetsBundle, DatasetTranforms
from machine_learning.classifier.loop import LearningConfig, best_epochs, cross_validation, final_training
from machine_learning.classifier.model import EmbeddingModel, ModelConfig

logger = logging.getLogger(__name__)

app = typer.Typer(
    name="Train classifier model",
    help="Run training loop over classifier model, use parameters defined in config file.",
)

AugmentationsConfigPath = Annotated[
    Path,
    typer.Option(
        "--augmentations-config",
        "-ac",
        help="File holding the json config providing augmentations' parameters.",
        exists=True,
        dir_okay=False,
        file_okay=True,
    ),
]
DatasetConfigPath = Annotated[
    Path,
    typer.Option(
        "--dataset-config",
        "-dc",
        help="File holding json config providing datasets splitting parameters.",
        exists=True,
        dir_okay=False,
        file_okay=True,
    ),
]
LearningConfigPath = Annotated[
    Path,
    typer.Option(
        "--learning-config",
        "-lc",
        help="File holding json config providing configurable learning parameters.",
        exists=True,
        dir_okay=False,
        file_okay=True,
    ),
]
ModelConfigPath = Annotated[
    Path,
    typer.Option(
        "--model-config",
        "-mc",
        help="File holding json config providing model architecture parameters.",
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
LogLevel = Annotated[
    str,
    typer.Option(
        "--log-level",
        "-ll",
        help="Logging level.",
    ),
]
LogStreamOutput = Annotated[
    Literal["stdout", "stderr"] | None,
    typer.Option(
        "--log-stream-handlers",
        "-ls",
        help="Stream logging handlers.",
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
    disable_progress_bars()


@app.command()
def main(
    augmentations_cfg_path: AugmentationsConfigPath = Path("configs/augmentations.json"),
    dataset_cfg_path: DatasetConfigPath = Path("configs/dataset.json"),
    learning_cfg_path: LearningConfigPath = Path("configs/learning.json"),
    model_cfg_path: ModelConfigPath = Path("configs/model.json"),
    seed: Seed = 67,
    log_level: LogLevel = "INFO",
    log_stream_output: LogStreamOutput = "stderr",
    log_file_outputs: LogFileOutputs = None,
):
    _setup_amd_gpu()
    _setup_transformers()
    setup_root_logger(
        LoggerConfig.from_outputs(
            level=log_level,
            file_outputs=log_file_outputs,
            stream_output=log_stream_output,
        )
    )

    augmentations_cfg = AugmentationsConfig.load(augmentations_cfg_path)
    dataset_cfg = DatasetConfig.load(dataset_cfg_path)
    learning_cfg = LearningConfig.load(learning_cfg_path)
    model_cfg = ModelConfig.load(model_cfg_path)

    rng = np.random.default_rng(seed=seed)
    _ = torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]

    transforms = DatasetTranforms(
        real=real_tf(augmentations_cfg.transformation, augmentations_cfg.real),
        rendered=rendered_tf(augmentations_cfg.transformation, augmentations_cfg.rendered),
        eval=eval_tf(augmentations_cfg.transformation),
    )

    bundle = DatasetsBundle.create(dataset_cfg, transforms, rng)

    model = EmbeddingModel(model_cfg)
    results = cross_validation(learning_cfg, model, bundle.cv, rng)
    epochs = best_epochs(results)

    logger.info(f"Final training for {epochs} epochs")
    final_training(learning_cfg, model, bundle.final, rng, epochs)


if __name__ == "__main__":
    app()

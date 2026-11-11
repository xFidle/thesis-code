import os
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
import typer

from machine_learning.classifier.augmentations import AugmentationsConfig, eval_tf, real_tf, rendered_tf
from machine_learning.classifier.dataset import DatasetConfig, DatasetsBundle, DatasetTranforms
from machine_learning.classifier.loop import LearningConfig, training_loop
from machine_learning.classifier.model import EmbeddingModel, ModelConfig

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
        default_factory=lambda: Path("configs/augmentations.json"),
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
        default_factory=lambda: Path("configs/dataset.json"),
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
        default_factory=lambda: Path("configs/learning.json"),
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
        default_factory=lambda: Path("configs/model.json"),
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
        default_factory=lambda: 67,
        help="Seed used to create numpy random number generator used across application.",
    ),
]


def _setup_amd_gpu() -> None:
    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"


def _setup_transformers() -> None:
    os.environ["TRANSFORMERS_NO_TQDM"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"


@app.command()
def main(
    augmentations_cfg_path: AugmentationsConfigPath,
    dataset_cfg_path: DatasetConfigPath,
    learning_cfg_path: LearningConfigPath,
    model_cfg_path: ModelConfigPath,
    seed: Seed,
):
    _setup_amd_gpu()
    _setup_transformers()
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
    print(model.backbone)
    training_loop(learning_cfg, model, bundle, rng)


if __name__ == "__main__":
    app()

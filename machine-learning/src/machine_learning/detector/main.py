import os
from pathlib import Path
from typing import Annotated

import typer

from machine_learning.detector.scripts import train_model


def _setup() -> None:
    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"


app = typer.Typer(
    name="Detector",
    help="Interact with YOLO detector - train and validate detector.",
)


@app.command(
    "train",
    help="Train YOLO detector with parameters defined in config file and evaluate it on the test split.",
)
def train_model_cmd(
    config_path: Annotated[
        Path,
        typer.Argument(
            help="File holding the YAML config providing model weights, dataset and training parameters.",
            exists=True,
            dir_okay=False,
            file_okay=True,
        ),
    ] = Path("configs/detector/defaults.yaml"),
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-ou",
            help="Directory where training run, weights and test metrics should be stored.",
        ),
    ] = Path("results/detector"),
) -> None:
    _setup()
    train_model(config_path, output)


if __name__ == "__main__":
    app()

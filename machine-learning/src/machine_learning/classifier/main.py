import os
from pathlib import Path
from typing import Annotated

import optuna
import typer
from transformers.utils.logging import disable_progress_bar

from machine_learning.classifier.scripts import benchmark_backbone, train_model, tune_hiperparameters, visualize_embeddings
from machine_learning.config import setup_root_logger


def _setup() -> None:
    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
    disable_progress_bar()


app = typer.Typer(
    name="Classifier",
    help="Interact with classifier - train, tune and perform evaluations.",
)


@app.command(
    "benchmark",
    help="Measure single-image inference time of the backbone defined in config file.",
)
def benchmark_cmd(
    image: Annotated[
        Path,
        typer.Argument(
            help="Image used for the measurement.",
            exists=True,
            dir_okay=False,
            file_okay=True,
        ),
    ],
    config_path: Annotated[
        Path,
        typer.Argument(
            help="File holding the YAML config providing backbone and transformation.",
            exists=True,
            dir_okay=False,
            file_okay=True,
        ),
    ] = Path("configs/defaults.yaml"),
    output: Annotated[
        Path,
        typer.Argument(
            help="Path where generated benchmark metrics should be stored.",
        ),
    ] = Path("results"),
) -> None:
    _setup()
    benchmark_backbone(image, config_path, output)


@app.command(
    "train",
    help="Run training loop in cv manner over classifier model, use parameters defined in config file and report collected metrics.",
)
def train_model_cmd(
    config_path: Annotated[
        Path,
        typer.Argument(
            help="File holding the YAML config providing experiment's parameters.",
            exists=True,
            dir_okay=False,
            file_okay=True,
        ),
    ] = Path("configs/defaults.yaml"),
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-ou",
            help="Path where accumulated metrics as csv and final model should be stored.",
        ),
    ] = None,
    log_level: Annotated[
        str,
        typer.Option(
            "--log-level",
            "-ll",
            help="Logging level.",
        ),
    ] = "INFO",
    log_file_outputs: Annotated[
        list[Path] | None,
        typer.Option(
            "--log-file-handlers",
            "-lf",
            help="File logging handlers.",
        ),
    ] = None,
) -> None:
    _setup()
    setup_root_logger(log_level, log_file_outputs)
    train_model(config_path, output, log_level, log_file_outputs)


@app.command(
    "tune",
    help="Tune hyperparameters marked with 'suggest' using Optuna, cross-validating each trial, and report the best config with its metrics.",
)
def tune_hiperparameters_cmd(
    config_path: Annotated[
        Path,
        typer.Argument(
            help="File holding the YAML config providing experiment's parameters, may contain 'suggest' specs.",
            exists=True,
            dir_okay=False,
            file_okay=True,
        ),
    ] = Path("configs/defaults.yaml"),
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-ou",
            help="Path where best config and its accumulated metrics should be stored.",
        ),
    ] = None,
    n_trials: Annotated[
        int,
        typer.Option(
            "--n-trials",
            "-nt",
            help="Number of Optuna trials to run.",
        ),
    ] = 15,
    storage: Annotated[
        Path | None,
        typer.Option(
            "--storage",
            "-st",
            help="SQLite file where Optuna stores trials, an existing study for the same config is resumed.",
        ),
    ] = None,
    log_level: Annotated[
        str,
        typer.Option(
            "--log-level",
            "-ll",
            help="Logging level.",
        ),
    ] = "INFO",
    log_file_outputs: Annotated[
        list[Path] | None,
        typer.Option(
            "--log-file-handlers",
            "-lf",
            help="File logging handlers.",
        ),
    ] = None,
) -> None:
    _setup()
    setup_root_logger(log_level, log_file_outputs)
    optuna.logging.disable_default_handler()
    optuna.logging.enable_propagation()
    tune_hiperparameters(config_path, output, n_trials, storage, log_level, log_file_outputs)


@app.command(
    "visualize",
    help="Visualize embeddings space using UMAP for a trained model.",
)
def visualize_cmd(
    run_dir: Annotated[
        Path,
        typer.Argument(
            help="Results directory holding model.pt, config.yaml and details.json.",
            exists=True,
            dir_okay=True,
            file_okay=False,
        ),
    ],
    classes: Annotated[
        list[str] | None,
        typer.Option(
            "--class",
            "-cl",
            help="Class to visualize. Repeatable. All classes are plotted when omitted.",
        ),
    ] = None,
    confused: Annotated[
        bool,
        typer.Option(
            "--confused",
            help="Visualize classes from the most confused pairs stored in details.json.",
        ),
    ] = False,
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Path where generated .png visualization should be stored.",
        ),
    ] = Path("embeddings.png"),
) -> None:
    if classes and confused:
        raise typer.BadParameter("--confused and --class are mutually exclusive.")
    _setup()
    visualize_embeddings(run_dir, classes, confused, output)


if __name__ == "__main__":
    app()

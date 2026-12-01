from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal

import optuna
import typer
from transformers.utils.logging import disable_progress_bar

from machine_learning.classifier.scripts import benchmark, gallery, selection, test, tune
from machine_learning.config import setup_root_logger


def _setup() -> None:
    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
    disable_progress_bar()


app = typer.Typer(
    name="Classifier",
    help="Interact with classifier - select, tune and perform evaluations.",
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
    ],
    output: Annotated[
        Path,
        typer.Argument(
            help="Path where generated benchmark metrics should be stored.",
        ),
    ],
    device: Annotated[
        Literal["cpu", "cuda"],
        typer.Option(
            "--device",
            "-d",
            help="Device the model runs on during the measurement.",
        ),
    ] = "cpu",
) -> None:
    _setup()
    benchmark(image, config_path, output, device)


@app.command(
    "selection",
    help="Run training loop in cv manner over classifier model, use parameters defined in config file and report collected metrics.",
)
def selection_cmd(
    config_path: Annotated[
        Path,
        typer.Argument(
            help="File holding the YAML config providing experiment's parameters.",
            exists=True,
            dir_okay=False,
            file_okay=True,
        ),
    ],
    output: Annotated[
        Path,
        typer.Argument(
            help="Path where config and accumulated metrics as csv should be stored.",
        ),
    ],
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
    selection(config_path, output, log_level, log_file_outputs)


@app.command(
    "tune",
    help="Tune hyperparameters marked with 'suggest' using Optuna, evaluating each trial on a single holdout split, and report the best config with its metrics.",
)
def tune_cmd(
    config_path: Annotated[
        Path,
        typer.Argument(
            help="File holding the YAML config providing experiment's parameters, may contain 'suggest' specs.",
            exists=True,
            dir_okay=False,
            file_okay=True,
        ),
    ],
    output: Annotated[
        Path,
        typer.Argument(
            help="Path where best config and its accumulated metrics should be stored.",
        ),
    ],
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
    tune(config_path, output, n_trials, storage, log_level, log_file_outputs)


@app.command(
    "test",
    help="Run full cross-validation to pick the epoch count, then train on all data for the median best epoch, evaluate on the test split and save the model.",
)
def test_cmd(
    config_path: Annotated[
        Path,
        typer.Argument(
            help="File holding the YAML config with both 'cv_dataset' and 'evaluation_dataset' set.",
            exists=True,
            dir_okay=False,
            file_okay=True,
        ),
    ],
    output: Annotated[
        Path,
        typer.Argument(
            help="Path where model, config, cross-validation and test metrics should be stored.",
        ),
    ],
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
    test(config_path, output, log_level, log_file_outputs)


@app.command(
    "gallery",
    help="Score the head saved by a `test` run on the test split against different galleries: real, rendered and all.",
)
def gallery_cmd(
    run: Annotated[
        Path,
        typer.Argument(
            help="Output directory of a `test` run, holding config.yaml and model.pt.",
            exists=True,
            dir_okay=True,
            file_okay=False,
        ),
    ],
    output: Annotated[
        Path,
        typer.Argument(
            help="Path gallery scores should be stored.",
        ),
    ],
) -> None:
    _setup()
    gallery(run, output)


if __name__ == "__main__":
    app()

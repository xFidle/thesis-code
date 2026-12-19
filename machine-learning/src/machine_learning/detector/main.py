from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

import typer

from machine_learning.config import setup_root_logger
from machine_learning.detector.scripts import baseline, evaluate, inspect, selection, test


def _setup() -> None:
    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"


app = typer.Typer(
    name="Detector",
    help="Interact with YOLO detector - evaluate zero-shot baseline, train and test detector.",
)


@app.callback()
def main() -> None:
    pass


@app.command(
    "baseline",
    help="Evaluate zero-shot YOLO-World on the test split, with every text prompt counted as the single lego set class.",
)
def baseline_cmd(
    config_path: Annotated[
        Path,
        typer.Argument(
            help="File holding the YAML config providing YOLO-World weights, dataset and text prompts.",
            exists=True,
            dir_okay=False,
            file_okay=True,
        ),
    ],
    output: Annotated[
        Path,
        typer.Argument(
            help="Path where config and test metrics should be stored.",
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
    baseline(config_path, output)


@app.command(
    "train",
    help="Run k-fold cross-validation of YOLO detector over train and val images, use parameters defined in config file and report collected metrics.",
)
def selection_cmd(
    config_path: Annotated[
        Path,
        typer.Argument(
            help="File holding the YAML config providing model weights, dataset and training parameters.",
            exists=True,
            dir_okay=False,
            file_okay=True,
        ),
    ],
    output: Annotated[
        Path,
        typer.Argument(
            help="Path where fold runs, config and accumulated metrics as csv should be stored.",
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
    selection(config_path, output)


@app.command(
    "test",
    help="Train on all train and val images for the median best epoch of the given selection run and export the model in every configured format and quantization.",
)
def test_cmd(
    config_path: Annotated[
        Path,
        typer.Argument(
            help="File holding the YAML config providing model weights, dataset, training and export parameters.",
            exists=True,
            dir_okay=False,
            file_okay=True,
        ),
    ],
    selection_dir: Annotated[
        Path,
        typer.Argument(
            help="Output directory of a `train` run, holding fold_<k> directories with results.csv.",
            exists=True,
            dir_okay=True,
            file_okay=False,
        ),
    ],
    output: Annotated[
        Path,
        typer.Argument(
            help="Path where trained model, exported models and config should be stored.",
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
    test(config_path, selection_dir, output)


@app.command(
    "evaluate",
    help="Validate every exported model of a final run on the test split with batch of one image and report its metrics, file size and per-image latency.",
)
def evaluate_cmd(
    run_dir: Annotated[
        Path,
        typer.Argument(
            help="Output directory of a `test` run, holding config.yaml and exported models.",
            exists=True,
            dir_okay=True,
            file_okay=False,
        ),
    ],
    output: Annotated[
        Path,
        typer.Argument(
            help="Path where validation results and metrics as csv of every model should be stored.",
        ),
    ],
    suffixes: Annotated[
        list[str],
        typer.Option(
            "--suffix",
            "-s",
            help="Suffix of model files to evaluate, e.g. .onnx. Can be passed multiple times.",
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
    evaluate(run_dir, output, suffixes)


@app.command(
    "inspect",
    help="Predict every fold's validation split of a selection run with its best weights and draw ground truth boxes in green and predicted boxes in red.",
)
def inspect_cmd(
    selection_dir: Annotated[
        Path,
        typer.Argument(
            help="Output directory of a `train` run, holding config.yaml and fold_<k> directories.",
            exists=True,
            dir_okay=True,
            file_okay=False,
        ),
    ],
    output: Annotated[
        Path,
        typer.Argument(
            help="Path where drawn validation images should be stored, one directory per fold.",
        ),
    ],
    conf: Annotated[
        float,
        typer.Option(
            "--conf",
            "-c",
            help="Confidence threshold of drawn predictions.",
        ),
    ] = 0.25,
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
    inspect(selection_dir, output, conf)


if __name__ == "__main__":
    app()

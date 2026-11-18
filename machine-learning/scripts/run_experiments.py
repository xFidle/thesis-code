from pathlib import Path
from typing import Annotated

import torch
import typer

from machine_learning.classifier.main import main

app = typer.Typer(
    name="Run experiments",
    help="Run classifier training for every experiment config that has no results yet.",
)

Configs = Annotated[
    Path,
    typer.Option(
        "--configs",
        "-c",
        help="Directory with experiment YAML configs.",
        exists=True,
        dir_okay=True,
        file_okay=False,
    ),
]
Output = Annotated[
    Path,
    typer.Option(
        "--output",
        "-ou",
        help="Directory where results and logs of each experiment are stored.",
    ),
]


@app.command()
def run(configs: Configs = Path("configs/experiments"), output: Output = Path("results")) -> None:
    for cfg in sorted(configs.glob("*.yaml")):
        if (output / cfg.stem).is_dir():
            continue
        main(config_path=cfg, output=output, log_file_outputs=[output / "logs" / f"{cfg.stem}.log"])
        torch.cuda.empty_cache()


if __name__ == "__main__":
    app()

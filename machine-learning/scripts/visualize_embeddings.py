from pathlib import Path
from typing import Annotated

import typer

from machine_learning.classifier import main as classifier
from machine_learning.classifier.visualization import confused_classes

app = typer.Typer(
    name="Run experiments",
    help="Run classifier training for every experiment config that has no results yet.",
)

Experiments = Annotated[
    Path,
    typer.Argument(
        help="Directory storing experiments results.",
        exists=True,
        dir_okay=True,
        file_okay=False,
    ),
]
Overwrite = Annotated[
    bool,
    typer.Option(
        "--overwrite",
        "-ow",
        help="Overwrite exisisting results.",
    ),
]


@app.command()
def run(experiments: Experiments = Path("results"), overwrite: Overwrite = False) -> None:
    for run in sorted(experiments.glob("*")):
        if not all((run / name).exists() for name in ("config.yaml", "model.pt", "details.json")):
            continue
        embeddings = run / "embeddings"
        embeddings.mkdir(exist_ok=True, parents=True)

        all_file = embeddings / "all.png"
        if not all_file.exists() or overwrite:
            classifier.visualize(run, output=all_file)

        confused_file = embeddings / "confused.png"
        if not confused_file.exists() or overwrite:
            classifier.visualize(run, confused=True, output=embeddings / "confused.png")

        for true, predicted in confused_classes(run / "details.json"):
            single_file = embeddings / f"{true}_vs_{predicted}.png"
            if not single_file.exists() or overwrite:
                classifier.visualize(run, classes=[true, predicted], output=embeddings / f"{true}_vs_{predicted}.png")


if __name__ == "__main__":
    app()

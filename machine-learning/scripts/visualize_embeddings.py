import json
import os
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import torch
import typer
import umap
from matplotlib.lines import Line2D
from torch.utils.data import DataLoader
from transformers.utils.logging import disable_progress_bar

from machine_learning.classifier.config import Config
from machine_learning.classifier.dataset import DatasetsBundle, DatasetTranforms, ImageDataset
from machine_learning.classifier.model import EmbeddingModel

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


class ImageSource(StrEnum):
    RENDER = "RENDER"
    REAL = "REAL"
    QUERY = "QUERY"


app = typer.Typer(
    name="Visualize embeddings",
    help="Visualize embeddings space using UMAP for provided neural network.",
)

RunDir = Annotated[
    Path,
    typer.Argument(
        help="Results directory holding model.pt, config.yaml and details.json.",
        exists=True,
        dir_okay=True,
        file_okay=False,
    ),
]
Output = Annotated[
    Path,
    typer.Option(
        "--output",
        "-o",
        help="Path where generated .png visualization should be stored.",
    ),
]
Classes = Annotated[
    list[str] | None,
    typer.Option(
        "--class",
        "-cl",
        help="Class to visualize. Repeatable. All classes are plotted when omitted.",
    ),
]
Confused = Annotated[
    bool,
    typer.Option(
        "--confused",
        help="Visualize classes from the most confused pairs stored in details.json.",
    ),
]


def _confused_classes(details: Path) -> list[str]:
    runs = json.loads(details.read_text())
    record = (runs.get("final") or runs["1"])[-1]
    return [name for pair in record["confused"] for name in (pair["true"], pair["predicted"])]


def _project(
    projections: dict[str, npt.NDArray[np.float32]],
    targets: npt.NDArray[np.int64],
    kinds: npt.NDArray[np.object_],
    classes: list[str],
    output: Path,
    show_legend: bool = True,
) -> None:
    plt.style.use("bmh")
    plt.grid(visible=True)  # pyright: ignore[reportUnknownMemberType]
    labels = np.unique(targets)
    markers = dict(zip(ImageSource, "^oX", strict=True))
    fig, axes = plt.subplots(1, len(projections), figsize=(16, 8), layout="constrained")
    for ax, (title, xy) in zip(axes, projections.items(), strict=True):
        for i, label in enumerate(labels):
            for kind, marker in markers.items():
                mask = (targets == label) & (kinds == kind)
                ax.scatter(*xy[mask].T, color=f"C{i}", marker=marker, edgecolors="white", linewidths=0.5)
        ax.set(title=title, xticks=[], yticks=[])
    classes_legend = [Line2D([], [], color=f"C{i}", marker="o", ls="", label=classes[int(l)]) for i, l in enumerate(labels)]
    source_legend = [Line2D([], [], color="gray", marker=m, ls="", label=k.title()) for k, m in markers.items()]
    fig.legend(handles=source_legend, title="Example type", loc="outside lower left", ncols=len(source_legend))  # pyright: ignore[reportUnknownMemberType]
    if show_legend:
        fig.legend(handles=classes_legend, title="Class", loc="outside lower right", ncols=len(classes_legend))  # pyright: ignore[reportUnknownMemberType]
    fig.savefig(output, dpi=200)  # pyright: ignore[reportUnknownMemberType]


def _setup_amd_gpu() -> None:
    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"


def _setup_transformers() -> None:
    disable_progress_bar()


@app.command()
def main(
    run: RunDir,
    classes: Classes = None,
    confused: Confused = False,
    output: Output = Path("embeddings.png"),
) -> None:
    if classes and confused:
        raise typer.BadParameter("--confused and --class are mutually exclusive.")

    _setup_amd_gpu()
    _setup_transformers()
    cfg = Config.load(run / "config.yaml")
    rng = np.random.default_rng(seed=cfg.seed)

    transforms = DatasetTranforms.from_config(cfg.augmentations)
    bundle = DatasetsBundle.create(cfg.dataset, transforms, rng)

    if cfg.use_cv:
        gallery, queries = bundle.final.gallery, bundle.final.test
    else:
        gallery, queries = bundle.cv[0].gallery, bundle.cv[0].val

    names = _confused_classes(run / "details.json") if confused else classes or bundle.classes
    labels = {bundle.classes.index(c) for c in names}
    gallery_entries = [e for e in gallery.entries if e.label in labels]
    query_entries = [e for e in queries.entries if e.label in labels]

    loader = DataLoader(
        ImageDataset(gallery_entries + query_entries),
        batch_size=cfg.learning.batch_size,
        num_workers=cfg.learning.n_workers,
    )
    model = EmbeddingModel.from_state(cfg.model, torch.load(run / "model.pt")).to(DEVICE)
    features, targets = model.extract_features(loader, DEVICE)
    embeddings = model.embed_features(features)

    n_gallery, n_query = len(gallery_entries), len(query_entries)
    kinds = np.empty(n_gallery + n_query, dtype=object)
    for i, entry in enumerate(gallery_entries):
        if entry.path.is_relative_to(cfg.dataset.real_dataset):
            kinds[i] = ImageSource.REAL
            continue
        if entry.path.is_relative_to(cfg.dataset.rendered_dataset):
            kinds[i] = ImageSource.RENDER
            continue
    kinds[n_gallery : n_gallery + n_query] = ImageSource.QUERY

    projections: dict[str, npt.NDArray[np.float32]] = {
        "Backbone features": umap.UMAP(metric="cosine", random_state=cfg.seed).fit_transform(features.cpu().numpy()),
        "Head embeddings": umap.UMAP(metric="cosine", random_state=cfg.seed).fit_transform(embeddings.cpu().numpy()),
    }
    _project(projections, targets.cpu().numpy(), kinds, bundle.classes, output, show_legend=bool(classes or confused))


if __name__ == "__main__":
    app()

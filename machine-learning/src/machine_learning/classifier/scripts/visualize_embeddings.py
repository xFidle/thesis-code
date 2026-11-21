import json
from enum import StrEnum
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import torch
import umap
from matplotlib.lines import Line2D
from torch.utils.data import DataLoader

from machine_learning.classifier.core.config import Config
from machine_learning.classifier.core.dataset import DatasetsBundle, DatasetTransforms, ImageDataset
from machine_learning.classifier.core.loop import DEVICE
from machine_learning.classifier.core.model import EmbeddingModel


class ImageSource(StrEnum):
    RENDER = "RENDER"
    REAL = "REAL"
    QUERY = "QUERY"


def _classes(details: Path) -> list[tuple[str, str]]:
    runs = json.loads(details.read_text())
    record = (runs.get("final") or runs["1"])[-1]
    return [(pair["true"], pair["predicted"]) for pair in record["confused"]]


def _plot(
    projections: dict[str, npt.NDArray[np.float32]],
    targets: npt.NDArray[np.int64],
    kinds: npt.NDArray[np.object_],
    classes: list[str],
    output: Path,
    detailed: bool,
) -> None:
    plt.style.use("bmh")
    labels = np.unique(targets)
    markers = dict(zip(ImageSource, "^oX", strict=True))
    fig, axes = plt.subplots(1, len(projections), figsize=(16, 8), layout="constrained")
    for ax, (title, xy) in zip(axes, projections.items(), strict=True):
        if detailed:
            for i, label in enumerate(labels):
                for kind, marker in markers.items():
                    mask = (targets == label) & (kinds == kind)
                    ax.scatter(
                        *xy[mask].T,
                        color=f"C{i}",
                        marker=marker,
                        s=42,
                        alpha=0.85,
                        edgecolors="white",
                        linewidths=0.5,
                        rasterized=True,
                    )
        else:
            colors = np.searchsorted(labels, targets) % 20
            ax.scatter(*xy.T, c=colors, cmap="tab20", vmin=0, vmax=19, s=3, alpha=0.6, linewidths=0, rasterized=True)
        ax.set_title(title, pad=10)
        ax.text(
            0.99,
            0.01,
            f"{len(xy):,} images · {len(labels)} classes",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=10,
            color="#6b6b66",
        )
        ax.set(xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2")
        ax.set_aspect("equal", adjustable="datalim")
    if detailed:
        source_legend = [
            Line2D([], [], color="#6b6b66", marker=m, ls="", markersize=8, label=k.title()) for k, m in markers.items()
        ]
        classes_legend = [
            Line2D([], [], color=f"C{i}", marker="o", ls="", markersize=8, label=classes[int(l)]) for i, l in enumerate(labels)
        ]
        fig.legend(handles=source_legend, loc="outside upper right", ncols=len(source_legend), frameon=False)  # pyright: ignore[reportUnknownMemberType]
        ncols = min(len(classes_legend), 10)
        fig.legend(handles=classes_legend, loc="outside lower center", ncols=ncols, frameon=False, columnspacing=1.2)  # pyright: ignore[reportUnknownMemberType]
    fig.savefig(output, dpi=300)  # pyright: ignore[reportUnknownMemberType]
    plt.close(fig)


def visualize_embeddings(
    run_dir: Path, classes: list[str] | None = None, confused: bool = False, output: Path = Path("embeddings.png")
) -> None:
    cfg = Config.load(run_dir / "config.yaml")
    rng = np.random.default_rng(seed=cfg.seed)

    transforms = DatasetTransforms.from_config(cfg.augmentations)
    bundle = DatasetsBundle.create(cfg.dataset, transforms, rng)
    gallery, queries = bundle.final.gallery, bundle.final.test

    names = [i for pair in _classes(run_dir / "details.json") for i in pair] if confused else classes or bundle.classes
    labels = {bundle.classes.index(c) for c in names}
    gallery_entries = [e for e in gallery.entries if e.label in labels]
    query_entries = [e for e in queries.entries if e.label in labels]

    loader = DataLoader(
        ImageDataset(gallery_entries + query_entries),
        batch_size=cfg.learning.batch_size,
        num_workers=cfg.learning.n_workers,
    )
    model = EmbeddingModel.from_state(cfg.model, torch.load(run_dir / "model.pt")).to(DEVICE)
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
        "Backbone features": umap.UMAP(metric="cosine", random_state=cfg.seed).fit_transform(features.cpu().numpy()),  # pyright: ignore[reportUnknownMemberType, reportPrivateImportUsage]
        "Head embeddings": umap.UMAP(metric="cosine", random_state=cfg.seed).fit_transform(embeddings.cpu().numpy()),  # pyright: ignore[reportUnknownMemberType, reportPrivateImportUsage]
    }
    _plot(projections, targets.cpu().numpy(), kinds, bundle.classes, output, detailed=bool(classes or confused))

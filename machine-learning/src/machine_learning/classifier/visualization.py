import json
from enum import StrEnum
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.lines import Line2D


class ImageSource(StrEnum):
    RENDER = "RENDER"
    REAL = "REAL"
    QUERY = "QUERY"


def confused_classes(details: Path) -> list[tuple[str, str]]:
    runs = json.loads(details.read_text())
    record = (runs.get("final") or runs["1"])[-1]
    return [(pair["true"], pair["predicted"]) for pair in record["confused"]]


def plot_projections(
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
                    ax.scatter(*xy[mask].T, color=f"C{i}", marker=marker, s=40, alpha=0.85, edgecolors="white", linewidths=0.5)
        else:
            colors = np.searchsorted(labels, targets) % 20
            ax.scatter(*xy.T, c=colors, cmap="tab20", vmin=0, vmax=19, s=4, alpha=0.7, linewidths=0)
        ax.set_title(title.upper(), loc="center", fontsize=14, pad=10)
        ax.set(xticks=[], yticks=[])
        ax.set_aspect("equal", adjustable="datalim")
    if detailed:
        source_legend = [Line2D([], [], color="gray", marker=m, ls="", label=k.title()) for k, m in markers.items()]
        classes_legend = [Line2D([], [], color=f"C{i}", marker="o", ls="", label=classes[int(l)]) for i, l in enumerate(labels)]
        fig.legend(handles=source_legend, loc="outside upper center", ncols=len(source_legend), frameon=False)  # pyright: ignore[reportUnknownMemberType]
        ncols = min(len(classes_legend), 5)
        fig.legend(handles=classes_legend, title="Class", loc="outside lower center", ncols=ncols, frameon=False)  # pyright: ignore[reportUnknownMemberType]
    fig.savefig(output, dpi=300)  # pyright: ignore[reportUnknownMemberType]
    plt.close(fig)

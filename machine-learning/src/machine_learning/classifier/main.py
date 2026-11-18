import json
import os
import shutil
from pathlib import Path
from typing import Annotated

import numpy as np
import numpy.typing as npt
import torch
import typer
import umap
from torch.utils.data import DataLoader
from transformers.utils.logging import disable_progress_bar

from machine_learning.classifier.config import Config
from machine_learning.classifier.dataset import DatasetsBundle, DatasetTranforms, ImageDataset
from machine_learning.classifier.loop import DEVICE, ModelState, best_epochs, cross_validation, final_training
from machine_learning.classifier.metrics import AccumulatedMetrics, details_dict, scores_df
from machine_learning.classifier.model import EmbeddingModel
from machine_learning.classifier.visualization import ImageSource, confused_classes, plot_projections
from machine_learning.config import setup_root_logger


def _setup_amd_gpu() -> None:
    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"


def _setup_transformers() -> None:
    disable_progress_bar()


app = typer.Typer(
    name="Classifier",
    help="Train classifier model and visualize its embedding space.",
)

ConfigPath = Annotated[
    Path,
    typer.Option(
        "--config",
        "-c",
        help="File holding the YAML config providing experiment's parameters.",
        exists=True,
        dir_okay=False,
        file_okay=True,
    ),
]
Output = Annotated[
    Path | None,
    typer.Option(
        "--output",
        "-ou",
        help="Path where accumulated metrics as csv and final model should be stored.",
    ),
]
LogLevel = Annotated[
    str,
    typer.Option(
        "--log-level",
        "-ll",
        help="Logging level.",
    ),
]
LogFileOutputs = Annotated[
    list[Path] | None,
    typer.Option(
        "--log-file-handlers",
        "-lf",
        help="File logging handlers.",
    ),
]


@app.command(help="Run training loop over classifier model, use parameters defined in config file.")
def run(
    config_path: ConfigPath = Path("configs/defaults.yaml"),
    output: Output = None,
    log_level: LogLevel = "INFO",
    log_file_outputs: LogFileOutputs = None,
) -> None:
    _setup_amd_gpu()
    _setup_transformers()
    setup_root_logger(log_level, log_file_outputs)
    cfg = Config.load(config_path)
    rng = np.random.default_rng(seed=cfg.seed)
    _ = torch.manual_seed(cfg.seed)  # pyright: ignore[reportUnknownMemberType]

    transforms = DatasetTranforms.from_config(cfg.augmentations)
    bundle = DatasetsBundle.create(cfg.dataset, transforms, rng)

    model = EmbeddingModel(cfg.model)
    folds = bundle.cv if cfg.use_cv else bundle.cv[:1]
    cv_models, cv_metrics = cross_validation(cfg.learning, model, folds, bundle.classes, rng)

    final_model: ModelState | None = None
    final_metrics: tuple[int, AccumulatedMetrics] | None = None
    if cfg.use_cv:
        epochs = best_epochs(cv_metrics)
        final_model, test_metrics = final_training(cfg.learning, model, bundle.final, bundle.classes, rng, epochs)
        final_metrics = (epochs, test_metrics)

    if output:
        base = output / f"{config_path.stem}"
        base.mkdir(exist_ok=True, parents=True)
        scores_df(cv_metrics, final_metrics).to_csv(base / "metrics.csv", index=False)
        with (base / "details.json").open("w", encoding="utf-8") as f:
            json.dump(details_dict(cv_metrics, final_metrics, bundle.classes), f, indent=2)
        torch.save(final_model or cv_models[1], base / "model.pt")
        shutil.copy(config_path, base / "config.yaml")


RunDir = Annotated[
    Path,
    typer.Argument(
        help="Results directory holding model.pt, config.yaml and details.json.",
        exists=True,
        dir_okay=True,
        file_okay=False,
    ),
]
PlotOutput = Annotated[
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


@app.command(help="Visualize embeddings space using UMAP for a trained model.")
def visualize(
    run_dir: RunDir,
    classes: Classes = None,
    confused: Confused = False,
    output: PlotOutput = Path("embeddings.png"),
) -> None:
    if classes and confused:
        raise typer.BadParameter("--confused and --class are mutually exclusive.")

    _setup_amd_gpu()
    _setup_transformers()
    cfg = Config.load(run_dir / "config.yaml")
    rng = np.random.default_rng(seed=cfg.seed)

    transforms = DatasetTranforms.from_config(cfg.augmentations)
    bundle = DatasetsBundle.create(cfg.dataset, transforms, rng)

    if cfg.use_cv:
        gallery, queries = bundle.final.gallery, bundle.final.test
    else:
        gallery, queries = bundle.cv[0].gallery, bundle.cv[0].val

    names = [i for pair in confused_classes(run_dir / "details.json") for i in pair] if confused else classes or bundle.classes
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
        "Backbone features": umap.UMAP(metric="cosine", random_state=cfg.seed).fit_transform(features.cpu().numpy()),
        "Head embeddings": umap.UMAP(metric="cosine", random_state=cfg.seed).fit_transform(embeddings.cpu().numpy()),
    }
    plot_projections(projections, targets.cpu().numpy(), kinds, bundle.classes, output, detailed=bool(classes or confused))


if __name__ == "__main__":
    app()

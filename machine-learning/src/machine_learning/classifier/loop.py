import time
from collections import defaultdict
from collections.abc import Generator
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel
from pytorch_metric_learning import losses, miners
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from torch.utils.data import DataLoader, Sampler, get_worker_info

from machine_learning.classifier.config import JSONConfig
from machine_learning.classifier.dataset import DatasetsBundle, ImageDataset, Sample
from machine_learning.classifier.model import EmbeddingModel

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
CONSOLE = Console()


def _format_scores(recalls: dict[int, float], mrp: float) -> str:
    scores = " ".join(f"R@{k}={v:.4f}" for k, v in recalls.items())
    return f"{scores} MRP={mrp:.4f}"


def _metrics_line(fold: int, epoch: int, epochs: int, elapsed: float, metrics: EpochMetrics) -> str:
    prefix = f"Fold {fold}: Epoch {epoch:>{len(str(epochs))}}/{epochs}: time={elapsed:.2f}s loss={metrics.loss:.4f}"
    return f"{prefix:<45} {_format_scores(metrics.recall_at_k, metrics.mrp)}"


def _baseline_line(fold: int, recalls: dict[int, float], mrp: float) -> str:
    prefix = f"Fold {fold} raw backbone:"
    return f"{prefix:<45} {_format_scores(recalls, mrp)}"


def _training_progress() -> Progress:
    return Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=None),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=CONSOLE,
    )


# TODO: add different samplers + different loss functions
class SamplerConfig(BaseModel, frozen=True):
    classes_per_batch: int
    images_per_batch: int


class LearningConfig(JSONConfig, frozen=True):
    epochs: int
    batch_size: int
    lr: float
    n_workers: int
    batch_hard_triplet_loss_margin: float
    early_stopping_threshold: int
    sampler: SamplerConfig


class PKSampler(Sampler[list[int]]):
    def __init__(
        self,
        targets: list[int],
        sampler_cfg: SamplerConfig,
        rng: np.random.Generator,
    ) -> None:
        self.targets = targets
        self.classes_per_batch = sampler_cfg.classes_per_batch
        self.images_per_batch = sampler_cfg.images_per_batch
        self.rng = rng

        self.n_batches = len(self.targets) // (self.classes_per_batch * self.images_per_batch)
        self.by_class: defaultdict[int, list[int]] = defaultdict(list)
        for i, target in enumerate(self.targets):
            self.by_class[target].append(i)

    def __len__(self):
        return self.n_batches

    def __iter__(self) -> Generator[list[int]]:
        for _ in range(self.n_batches):
            classes = self.rng.choice(list(self.by_class), self.classes_per_batch, replace=False)
            yield [i for c in classes for i in self.rng.choice(self.by_class[c], self.images_per_batch, replace=False)]


def mrp(
    gallery_embeddings: torch.Tensor,
    gallery_labels: torch.Tensor,
    val_embeddings: torch.Tensor,
    val_labels: torch.Tensor,
) -> float:
    gallery_embeddings, val_embeddings = F.normalize(gallery_embeddings, dim=1), F.normalize(val_embeddings, dim=1)
    sim = val_embeddings @ gallery_embeddings.T
    indices = sim.argsort(dim=1, descending=True)
    labels = gallery_labels[indices]
    matches = labels == val_labels.unsqueeze(1)
    first_positive = matches.int().argmax(dim=1) + 1
    reciprocal_ranks = torch.where(matches.any(dim=1), 1.0 / first_positive.float(), 0.0)
    return reciprocal_ranks.mean().item()


def recall_at_k(
    gallery_embeddings: torch.Tensor,
    gallery_labels: torch.Tensor,
    val_embeddings: torch.Tensor,
    val_labels: torch.Tensor,
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[int, float]:
    gallery_embeddings, val_embeddings = F.normalize(gallery_embeddings, dim=1), F.normalize(val_embeddings, dim=1)
    sim = val_embeddings @ gallery_embeddings.T
    indices = sim.topk(max(ks), dim=1).indices
    labels = gallery_labels[indices]
    matches = labels == val_labels.unsqueeze(1)
    return {k: matches[:, :k].any(dim=1).float().mean().item() for k in ks}


class EvaluationEmbeddings:
    def __init__(self, model: EmbeddingModel, loader: DataLoader[Sample]) -> None:
        self.model = model
        self.loader = loader
        self.cached = model.extract_features(loader, DEVICE) if model.frozen_backbone else None

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cached is None:
            return self.model.extract_embeddings(self.loader, DEVICE)
        features, labels = self.cached
        return self.model.embed_features(features), labels

    def features(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cached is None:
            return self.model.extract_features(self.loader, DEVICE)
        return self.cached


@dataclass(frozen=True)
class EpochMetrics:
    loss: float
    mrp: float
    recall_at_k: dict[int, float]


def _seed_worker(_: int) -> None:
    info = get_worker_info()
    assert info is not None
    cast(ImageDataset, info.dataset).reseed(torch.initial_seed())


def training_loop(
    learning_cfg: LearningConfig, model: EmbeddingModel, bundle: DatasetsBundle, rng: np.random.Generator
) -> dict[int, list[EpochMetrics]]:
    model = model.to(DEVICE)
    result: dict[int, list[EpochMetrics]] = {}
    for fold, (train, gallery, val) in enumerate(bundle.folds(), start=1):
        sampler = PKSampler(train.targets, learning_cfg.sampler, rng)

        train_loader = DataLoader(
            train,
            batch_sampler=sampler,
            num_workers=learning_cfg.n_workers,
            worker_init_fn=_seed_worker,
        )
        gallery_loader = DataLoader(
            gallery,
            batch_size=learning_cfg.batch_size,
            num_workers=learning_cfg.n_workers,
            worker_init_fn=_seed_worker,
        )
        val_loader = DataLoader(
            val,
            batch_size=learning_cfg.batch_size,
            num_workers=learning_cfg.n_workers,
            worker_init_fn=_seed_worker,
        )

        model.eval()
        gallery_eval = EvaluationEmbeddings(model, gallery_loader)
        val_eval = EvaluationEmbeddings(model, val_loader)

        gallery_features, gallery_labels = gallery_eval.features()
        val_features, val_labels = val_eval.features()
        baseline_recalls = recall_at_k(gallery_features, gallery_labels, val_features, val_labels, (1, 3, 5, 10))
        baseline_mrp = mrp(gallery_features, gallery_labels, val_features, val_labels)
        print(_baseline_line(fold, baseline_recalls, baseline_mrp))

        optimizer = torch.optim.AdamW(model.head.parameters(), lr=learning_cfg.lr)
        loss_fn = losses.TripletMarginLoss(margin=learning_cfg.batch_hard_triplet_loss_margin)
        miner = miners.BatchHardMiner()

        samples_per_epoch = len(train_loader) * learning_cfg.sampler.classes_per_batch * learning_cfg.sampler.images_per_batch

        with _training_progress() as progress:
            batch_task = progress.add_task("Samples", total=samples_per_epoch)
            epoch_task = progress.add_task(f"Fold {fold} epochs", total=learning_cfg.epochs)

            metrics: list[EpochMetrics] = []
            for epoch in range(learning_cfg.epochs):
                progress.reset(batch_task, total=samples_per_epoch, description=f"Epoch {epoch + 1} samples")

                training_losses: list[float] = []
                model.train()

                start = time.perf_counter()
                for images, labels in train_loader:
                    images, labels = images.to(DEVICE), labels.to(DEVICE)
                    embeddings = model.forward(images)
                    optimizer.zero_grad()
                    loss = loss_fn(embeddings, labels, miner(embeddings, labels))
                    loss.backward()
                    optimizer.step()  # pyright: ignore[reportUnknownMemberType]
                    training_losses.append(loss.item())
                    progress.advance(batch_task, images.size(0))
                elapsed = time.perf_counter() - start

                model.eval()
                gallery_embeddings, gallery_labels = gallery_eval()
                val_embeddings, val_labels = val_eval()
                recall_values = recall_at_k(gallery_embeddings, gallery_labels, val_embeddings, val_labels, (1, 3, 5, 10))
                mrp_value = mrp(gallery_embeddings, gallery_labels, val_embeddings, val_labels)
                metric = EpochMetrics(float(np.mean(training_losses)), mrp_value, recall_values)
                metrics.append(metric)

                print(_metrics_line(fold, epoch + 1, learning_cfg.epochs, elapsed, metric))
                progress.advance(epoch_task)

            result[fold] = metrics

    return result

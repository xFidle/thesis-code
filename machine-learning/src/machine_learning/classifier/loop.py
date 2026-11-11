import copy
import time
from collections import defaultdict
from collections.abc import Generator
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel
from pytorch_metric_learning import losses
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


def _format_scores(recalls: dict[int, float], mrp: float, map_r: float) -> str:
    scores = " ".join(f"R@{k}={v:.4f}" for k, v in recalls.items())
    return f"{scores} MRP={mrp:.4f} MAP@R={map_r:.4f}"


def _metrics_line(fold: int, epoch: int, epochs: int, elapsed: float, metrics: EpochMetrics) -> str:
    prefix = f"Fold {fold}: Epoch {epoch:>{len(str(epochs))}}/{epochs}: time={elapsed:.2f}s loss={metrics.loss:.4f}"
    return f"{prefix:<45} {_format_scores(metrics.recall_at_k, metrics.mrp, metrics.map_at_r)}"


def _baseline_line(fold: int, recalls: dict[int, float], mrp: float, map_r: float) -> str:
    prefix = f"Fold {fold} raw backbone:"
    return f"{prefix:<45} {_format_scores(recalls, mrp, map_r)}"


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


class CosFaceConfig(BaseModel, frozen=True):
    margin: float
    scale: float
    lr: float


class LearningConfig(JSONConfig, frozen=True):
    epochs: int
    batch_size: int
    lr: float
    n_workers: int
    cosface: CosFaceConfig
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


def similarity_matrix(gallery_embeddings: torch.Tensor, val_embeddings: torch.Tensor) -> torch.Tensor:
    gallery_embeddings = F.normalize(gallery_embeddings, dim=1)
    val_embeddings = F.normalize(val_embeddings, dim=1)
    sim = val_embeddings @ gallery_embeddings.T
    return sim


def mrp(
    sim: torch.Tensor,
    gallery_labels: torch.Tensor,
    val_labels: torch.Tensor,
) -> float:
    indices = sim.argsort(dim=1, descending=True)
    labels = gallery_labels[indices]
    matches = labels == val_labels.unsqueeze(1)
    first_positive = matches.int().argmax(dim=1) + 1
    reciprocal_ranks = torch.where(matches.any(dim=1), 1.0 / first_positive.float(), 0.0)
    return reciprocal_ranks.mean().item()


def map_at_r(
    sim: torch.Tensor,
    gallery_labels: torch.Tensor,
    val_labels: torch.Tensor,
) -> float:
    # `r` the number of gallery items of each class
    r = (gallery_labels.unsqueeze(0) == val_labels.unsqueeze(1)).sum(dim=1)
    max_r = int(r.max().item())
    if max_r == 0:
        return 0.0
    indices = sim.topk(max_r, dim=1).indices
    ranks = torch.arange(1, max_r + 1, device=DEVICE)
    matches = (gallery_labels[indices] == val_labels.unsqueeze(1)) & (ranks.unsqueeze(0) <= r.unsqueeze(1))
    precisions = matches.cumsum(dim=1) / ranks
    average_precisions = (precisions * matches).sum(dim=1) / r.clamp(min=1)
    return average_precisions.mean().item()


def recall_at_k(
    sim: torch.Tensor,
    gallery_labels: torch.Tensor,
    val_labels: torch.Tensor,
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[int, float]:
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
    map_at_r: float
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
        sim = similarity_matrix(gallery_features, val_features)
        baseline_recalls = recall_at_k(sim, gallery_labels, val_labels, (1, 3, 5, 10))
        baseline_mrp = mrp(sim, gallery_labels, val_labels)
        baseline_map_r = map_at_r(sim, gallery_labels, val_labels)
        print(_baseline_line(fold, baseline_recalls, baseline_mrp, baseline_map_r))

        cosface = learning_cfg.cosface
        loss_fn = losses.CosFaceLoss(
            num_classes=len(bundle.classes), embedding_size=model.head.n, margin=cosface.margin, scale=cosface.scale
        ).to(DEVICE)
        optimizer = torch.optim.RMSprop(
            [
                {"params": model.head.parameters(), "lr": learning_cfg.lr},
                {"params": loss_fn.parameters(), "lr": cosface.lr},
            ]
        )

        samples_per_epoch = len(train_loader) * learning_cfg.sampler.classes_per_batch * learning_cfg.sampler.images_per_batch

        with _training_progress() as progress:
            batch_task = progress.add_task("Samples", total=samples_per_epoch)
            epoch_task = progress.add_task(f"Fold {fold} epochs", total=learning_cfg.epochs)

            metrics: list[EpochMetrics] = []
            best_map_r = -1.0
            best_state = copy.deepcopy(model.head.state_dict())
            epochs_without_improvement = 0
            for epoch in range(learning_cfg.epochs):
                progress.reset(batch_task, total=samples_per_epoch, description=f"Epoch {epoch + 1} samples")

                training_losses: list[float] = []
                model.train()

                start = time.perf_counter()
                for images, labels in train_loader:
                    images, labels = images.to(DEVICE), labels.to(DEVICE)
                    embeddings = model.forward(images)
                    optimizer.zero_grad()
                    loss = loss_fn(embeddings, labels)
                    loss.backward()
                    optimizer.step()  # pyright: ignore[reportUnknownMemberType]
                    training_losses.append(loss.item())
                    progress.advance(batch_task, images.size(0))
                elapsed = time.perf_counter() - start

                model.eval()
                gallery_embeddings, gallery_labels = gallery_eval()
                val_embeddings, val_labels = val_eval()
                sim = similarity_matrix(gallery_embeddings, val_embeddings)
                recall_values = recall_at_k(sim, gallery_labels, val_labels, (1, 3, 5, 10))
                mrp_value = mrp(sim, gallery_labels, val_labels)
                map_r_value = map_at_r(sim, gallery_labels, val_labels)
                metric = EpochMetrics(float(np.mean(training_losses)), mrp_value, map_r_value, recall_values)
                print(_metrics_line(fold, epoch + 1, learning_cfg.epochs, elapsed, metric))

                metrics.append(metric)
                progress.advance(epoch_task)

                if map_r_value > best_map_r:
                    best_map_r = map_r_value
                    best_state = copy.deepcopy(model.head.state_dict())
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= learning_cfg.early_stopping_threshold:
                        print(f"Fold {fold}: early stopping, best MAP@R={best_map_r:.4f}")
                        break

            model.head.load_state_dict(best_state)

            result[fold] = metrics

    return result

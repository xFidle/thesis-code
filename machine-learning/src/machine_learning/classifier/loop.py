import copy
import logging
import time
from collections import defaultdict
from collections.abc import Generator
from typing import cast

import numpy as np
import torch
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
from machine_learning.classifier.metrics import AccumulatedMetrics, similarity_matrix
from machine_learning.classifier.model import EmbeddingModel

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
CONSOLE = Console()


logger = logging.getLogger(__name__)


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
    early_stopping_threshold: int
    cosface: CosFaceConfig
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


def _seed_worker(_: int) -> None:
    info = get_worker_info()
    assert info is not None
    cast(ImageDataset, info.dataset).reseed(torch.initial_seed())


class _Trainer:
    def __init__(
        self,
        learning_cfg: LearningConfig,
        model: EmbeddingModel,
        loader: DataLoader[Sample],
        progress: Progress,
    ) -> None:
        self.model = model
        self.loader = loader
        self.loss_fn = losses.CosFaceLoss(
            cast(ImageDataset, loader.dataset).n_classes,
            model.head.n,
            learning_cfg.cosface.margin,
            learning_cfg.cosface.scale,
        ).to(DEVICE)
        self.optimizer = torch.optim.RMSprop(
            [
                {"params": model.head.parameters(), "lr": learning_cfg.lr},
                {"params": self.loss_fn.parameters(), "lr": learning_cfg.cosface.lr},
            ]
        )
        self.samples_per_epoch = len(loader) * learning_cfg.sampler.classes_per_batch * learning_cfg.sampler.images_per_batch
        self.progress = progress
        self.batch_task = progress.add_task("Samples", total=self.samples_per_epoch)
        self.epochs_done = 0

    def epoch(self) -> float:
        self.epochs_done += 1
        self.progress.reset(self.batch_task, total=self.samples_per_epoch, description=f"Epoch {self.epochs_done} samples")
        self.model.train()
        training_losses: list[float] = []
        for images, labels in self.loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            embeddings = self.model.forward(images)
            self.optimizer.zero_grad()
            loss = self.loss_fn(embeddings, labels)
            loss.backward()
            self.optimizer.step()  # pyright: ignore[reportUnknownMemberType]
            training_losses.append(loss.item())
            self.progress.advance(self.batch_task, images.size(0))
        self.model.eval()
        return float(np.mean(training_losses))


def cross_validation(
    learning_cfg: LearningConfig, model: EmbeddingModel, bundle: DatasetsBundle, rng: np.random.Generator
) -> dict[int, list[AccumulatedMetrics]]:
    model = model.to(DEVICE)
    initial_head = copy.deepcopy(model.head.state_dict())
    epochs = learning_cfg.epochs

    result: dict[int, list[AccumulatedMetrics]] = {}
    for fold, (train, gallery, val) in enumerate(bundle.folds(), start=1):
        model.head.load_state_dict(initial_head)
        model.eval()

        train_loader = DataLoader(
            train,
            batch_sampler=PKSampler(train.targets, learning_cfg.sampler, rng),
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

        gallery_eval = EvaluationEmbeddings(model, gallery_loader)
        val_eval = EvaluationEmbeddings(model, val_loader)

        gallery_features, gallery_labels = gallery_eval.features()
        val_features, val_labels = val_eval.features()

        sim = similarity_matrix(gallery_features, val_features)
        baseline = AccumulatedMetrics.from_sim_matrix(sim, gallery_labels, val_labels)
        logger.info(f"F{fold} raw backbone: {baseline}")

        metrics: list[AccumulatedMetrics] = []
        best_state = copy.deepcopy(model.head.state_dict())
        best_map_r = -1.0
        epochs_without_improvement = 0
        with _training_progress() as progress:
            trainer = _Trainer(learning_cfg, model, train_loader, progress)
            epoch_task = progress.add_task(f"F{fold} epochs", total=epochs)
            for epoch in range(epochs):
                start = time.perf_counter()
                loss = trainer.epoch()
                elapsed = time.perf_counter() - start
                progress.advance(epoch_task)

                gallery_embeddings, gallery_labels = gallery_eval()
                val_embeddings, val_labels = val_eval()
                sim = similarity_matrix(gallery_embeddings, val_embeddings)
                metric = AccumulatedMetrics.from_sim_matrix(sim, gallery_labels, val_labels, loss)
                logger.info(f"F{fold}: epoch {epoch + 1}/{epochs}: time={elapsed:.2f}s {metric}")
                metrics.append(metric)

                if metric.map_at_r > best_map_r:
                    best_map_r = metric.map_at_r
                    best_state = copy.deepcopy(model.head.state_dict())
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= learning_cfg.early_stopping_threshold:
                        logger.info(f"F{fold}: early stopping, best MAP@R={best_map_r:.4f}")
                        break

        model.head.load_state_dict(best_state)
        result[fold] = metrics

    model.head.load_state_dict(initial_head)
    return result


def best_epochs(results: dict[int, list[AccumulatedMetrics]]) -> int:
    best = [max(range(len(metrics)), key=lambda i: metrics[i].map_at_r) + 1 for metrics in results.values()]
    return int(np.median(best))


def final_training(
    learning_cfg: LearningConfig, model: EmbeddingModel, bundle: DatasetsBundle, rng: np.random.Generator, epochs: int
) -> AccumulatedMetrics:
    model = model.to(DEVICE)
    train_loader = DataLoader(
        bundle.train,
        batch_sampler=PKSampler(bundle.train.targets, learning_cfg.sampler, rng),
        num_workers=learning_cfg.n_workers,
        worker_init_fn=_seed_worker,
    )

    with _training_progress() as progress:
        trainer = _Trainer(learning_cfg, model, train_loader, progress)
        epoch_task = progress.add_task("Final epochs", total=epochs)
        for epoch in range(epochs):
            start = time.perf_counter()
            loss = trainer.epoch()
            elapsed = time.perf_counter() - start
            progress.advance(epoch_task)
            logger.info(f"Final: epoch {epoch + 1}/{epochs}: time={elapsed:.2f}s loss={loss:.4f}")

    gallery_loader = DataLoader(
        bundle.gallery,
        batch_size=learning_cfg.batch_size,
        num_workers=learning_cfg.n_workers,
        worker_init_fn=_seed_worker,
    )
    test_loader = DataLoader(
        bundle.test,
        batch_size=learning_cfg.batch_size,
        num_workers=learning_cfg.n_workers,
        worker_init_fn=_seed_worker,
    )

    gallery_embeddings, gallery_labels = model.extract_embeddings(gallery_loader, DEVICE)
    test_embeddings, test_labels = model.extract_embeddings(test_loader, DEVICE)

    sim = similarity_matrix(gallery_embeddings, test_embeddings)
    result = AccumulatedMetrics.from_sim_matrix(sim, gallery_labels, test_labels)
    logger.info(f"Final test: {result}")
    return result

import copy
import logging
import time
from collections import defaultdict
from collections.abc import Generator, Sequence
from typing import Self, cast

import numpy as np
import torch
from pydantic import BaseModel, model_validator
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

from machine_learning.classifier.dataset import DatasetFinal, DatasetFold, ImageDataset, Sample
from machine_learning.classifier.loss import LossConfig, build_loss_fn
from machine_learning.classifier.metrics import AccumulatedMetrics, similarity_matrix
from machine_learning.classifier.model import EmbeddingModel
from machine_learning.config import YAMLConfig

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


logger = logging.getLogger(__name__)


def _training_progress() -> Progress:
    return Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=None),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=Console(stderr=True),
    )


class SamplerConfig(BaseModel, frozen=True):
    classes_per_batch: int
    images_per_class: int


class LearningConfig(YAMLConfig, frozen=True):
    epochs: int
    batch_size: int
    lr: float
    n_workers: int
    early_stopping_threshold: int
    loss: LossConfig
    sampler: SamplerConfig

    @model_validator(mode="after")
    def check_sampler_for_loss(self) -> Self:
        if self.loss.requires_positive_pairs and self.sampler.images_per_class < 2:
            raise ValueError(f"Loss '{self.loss.name}' needs at least 2 images per class in a batch.")
        return self


class PKSampler(Sampler[list[int]]):
    """
    Sampler used for batch creation. Batches are constructed by first randomly sampling P classes,
    and then randomly sampling K images for each of the P classes. P and K can be set through config.
    """

    def __init__(
        self,
        targets: list[int],
        sampler_cfg: SamplerConfig,
        rng: np.random.Generator,
    ) -> None:
        self.targets = targets
        self.classes_per_batch = sampler_cfg.classes_per_batch
        self.images_per_batch = sampler_cfg.images_per_class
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
    """
    Calculates embeddings for dataset presented in loader. Should be created once,
    preferably at before starting training, to prevent performing same calculations whenever
    model needs to be evaluated, because backbone pass-through is usually expensive. Embeddings
    are cached only if backbone is frozen.
    """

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
    """Reseeds augmentations seed sequence to ensure that each worker generates different images."""
    info = get_worker_info()
    assert info is not None
    cast(ImageDataset, info.dataset).reseed(torch.initial_seed())


class _Trainer:
    """Exposes epoch method to simplify trainingi process across differently configured loops."""

    def __init__(
        self,
        learning_cfg: LearningConfig,
        model: EmbeddingModel,
        loader: DataLoader[Sample],
        progress: Progress,
    ) -> None:
        self.model = model
        self.loader = loader
        self.loss_fn = build_loss_fn(learning_cfg.loss, cast(ImageDataset, loader.dataset).n_classes, model.head.n).to(DEVICE)
        self.optimizer = torch.optim.RMSprop(
            [
                {"params": model.head.parameters(), "lr": learning_cfg.lr},
                *self.loss_fn.param_groups(),
            ]
        )
        self.samples_per_epoch = len(loader) * learning_cfg.sampler.classes_per_batch * learning_cfg.sampler.images_per_class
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
    learning_cfg: LearningConfig, model: EmbeddingModel, cv: Sequence[DatasetFold], classes: list[str], rng: np.random.Generator
) -> dict[int, list[AccumulatedMetrics]]:
    """
    Runs cross-validation loop on previously prepared dataset.
    Each result is logged and stored, early stopping is applied as well to prevent overfitting.
    """
    model = model.to(DEVICE)
    initial_head = copy.deepcopy(model.head.state_dict())
    epochs = learning_cfg.epochs

    result: dict[int, list[AccumulatedMetrics]] = {}
    for i, fold in enumerate(cv, start=1):
        model.head.load_state_dict(initial_head)
        model.eval()

        train_loader = DataLoader(
            fold.train,
            batch_sampler=PKSampler(fold.train.targets, learning_cfg.sampler, rng),
            num_workers=learning_cfg.n_workers,
            worker_init_fn=_seed_worker,
        )
        gallery_loader = DataLoader(
            fold.gallery,
            batch_size=learning_cfg.batch_size,
            num_workers=learning_cfg.n_workers,
            worker_init_fn=_seed_worker,
        )
        val_loader = DataLoader(
            fold.val,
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
        logger.info(f"F{i}: Backbone score:\n\t{baseline.as_string(classes)}")

        metrics: list[AccumulatedMetrics] = []
        best_state = copy.deepcopy(model.head.state_dict())
        best_map_r = -1.0
        epochs_without_improvement = 0
        with _training_progress() as progress:
            trainer = _Trainer(learning_cfg, model, train_loader, progress)
            epoch_task = progress.add_task(f"F{i} epochs", total=epochs)
            for epoch in range(epochs):
                start = time.perf_counter()
                loss = trainer.epoch()
                elapsed = time.perf_counter() - start
                progress.advance(epoch_task)

                gallery_embeddings, gallery_labels = gallery_eval()
                val_embeddings, val_labels = val_eval()
                sim = similarity_matrix(gallery_embeddings, val_embeddings)
                metric = AccumulatedMetrics.from_sim_matrix(sim, gallery_labels, val_labels, loss)
                logger.info(
                    f"F{i}: epoch {epoch + 1}/{epochs}:\n\ttime={elapsed:.2f}s loss={loss:.2f}\n\t{metric.as_string(classes)}"
                )
                metrics.append(metric)

                if metric.map_at_r > best_map_r:
                    best_map_r = metric.map_at_r
                    best_state = copy.deepcopy(model.head.state_dict())
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= learning_cfg.early_stopping_threshold:
                        logger.info(f"F{i}: early stopping, best MAP@R={best_map_r:.4f}")
                        break

        model.head.load_state_dict(best_state)
        result[i] = metrics

    model.head.load_state_dict(initial_head)
    return result


def best_epochs(results: dict[int, list[AccumulatedMetrics]]) -> int:
    """Takes the epoch with the highest validation MAP@R in each cross-validation fold and returns the median."""
    best = [max(range(len(metrics)), key=lambda i: metrics[i].map_at_r) + 1 for metrics in results.values()]
    return int(np.median(best))


def final_training(
    learning_cfg: LearningConfig,
    model: EmbeddingModel,
    final: DatasetFinal,
    classes: list[str],
    rng: np.random.Generator,
    epochs: int,
) -> AccumulatedMetrics:
    """
    Train on the full training set for a fixed number of epochs, then evaluate on the test set.
    There is no validation during training. The epoch count comes from cross-validation.
    """
    model = model.to(DEVICE)
    train_loader = DataLoader(
        final.train,
        batch_sampler=PKSampler(final.train.targets, learning_cfg.sampler, rng),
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
            logger.info(f"Final: Epoch {epoch + 1}/{epochs}:\n\ttime={elapsed:.2f}s loss={loss:.4f}")

    gallery_loader = DataLoader(
        final.gallery,
        batch_size=learning_cfg.batch_size,
        num_workers=learning_cfg.n_workers,
        worker_init_fn=_seed_worker,
    )
    test_loader = DataLoader(
        final.test,
        batch_size=learning_cfg.batch_size,
        num_workers=learning_cfg.n_workers,
        worker_init_fn=_seed_worker,
    )

    gallery_embeddings, gallery_labels = model.extract_embeddings(gallery_loader, DEVICE)
    test_embeddings, test_labels = model.extract_embeddings(test_loader, DEVICE)

    sim = similarity_matrix(gallery_embeddings, test_embeddings)
    metrics = AccumulatedMetrics.from_sim_matrix(sim, gallery_labels, test_labels)
    logger.info(f"Final test:\n\t{metrics.as_string(classes)}")
    return metrics

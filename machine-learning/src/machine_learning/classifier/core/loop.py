import copy
import logging
import time
from collections import defaultdict
from collections.abc import Generator, Sequence
from typing import Self, cast

import numpy as np
import torch
import torch.nn.functional as F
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

from machine_learning.classifier.core.dataset import DatasetFinal, DatasetFold, ImageDataset, Sample
from machine_learning.classifier.core.loss import LossConfig, build_loss_fn
from machine_learning.classifier.core.metrics import AccumulatedMetrics, similarity_matrix
from machine_learning.classifier.core.model import EmbeddingModel, ModelState
from machine_learning.classifier.core.optuna import Suggestable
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
    classes_per_batch: Suggestable[int]
    images_per_class: Suggestable[int]
    hard_frac: Suggestable[float] = 0.0
    n_neighbors: Suggestable[int] = 10


class LearningConfig(YAMLConfig, frozen=True):
    epochs: int
    batch_size: int
    n_workers: int
    early_stopping_threshold: int
    loss: LossConfig
    lr: Suggestable[float]
    weight_decay: Suggestable[float] = 0.01
    sampler: SamplerConfig | None = None

    @model_validator(mode="after")
    def check_sampler_for_loss(self) -> Self:
        if not self.loss.requires_positive_pairs:
            return self
        if self.sampler is None:
            raise ValueError(f"Loss '{self.loss.name}' needs a sampler config.")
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
        self.hard_frac = sampler_cfg.hard_frac
        self.n_neighbors = sampler_cfg.n_neighbors
        self.rng = rng
        self.neighbors: torch.Tensor | None = None

        self.n_batches = len(self.targets) // (self.classes_per_batch * self.images_per_batch)
        self.by_class: defaultdict[int, list[int]] = defaultdict(list)
        for i, target in enumerate(self.targets):
            self.by_class[target].append(i)

    def __len__(self):
        return self.n_batches

    def set_neighbors(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        """
        Setups cetnroid based similarity matrix between different classes.
        Finally creates tensor that contains n nearest neighbors of given class.
        """
        n_classes = int(labels.max().item()) + 1
        sums = torch.zeros(n_classes, features.size(1), device=features.device)
        centroids = F.normalize(sums.index_add_(0, labels, F.normalize(features, dim=1)), dim=1)
        sim = centroids @ centroids.T
        sim.fill_diagonal_(-torch.inf)
        sim[:, torch.bincount(labels, minlength=n_classes) == 0] = -torch.inf
        self.neighbors = sim.topk(min(self.n_neighbors, n_classes - 1), dim=1).indices

    def _hard_classes(self, n_hard: int) -> list[int]:
        """
        Generates array of classes, where n of them are considered as hard for one, randomly seeded class.
        Rest of the classes is filled randomly from what is left.
        """
        assert self.neighbors is not None
        all_classes = list(self.by_class)
        seed = int(self.rng.choice(all_classes))
        pool = [c for c in cast(list[int], self.neighbors[seed].tolist()) if c in self.by_class]  # pyright: ignore[reportUnknownMemberType]
        hard = [int(c) for c in self.rng.choice(pool, min(n_hard, len(pool)), replace=False)]
        rest = [int(c) for c in self.rng.choice(all_classes, self.classes_per_batch - 1 - len(hard), replace=True)]
        return [seed, *hard, *rest]

    def __iter__(self) -> Generator[list[int]]:
        n_hard = round((self.classes_per_batch - 1) * self.hard_frac) if self.neighbors is not None else 0
        for _ in range(self.n_batches):
            if n_hard > 0:
                classes = self._hard_classes(n_hard)
            else:
                classes = self.rng.choice(list(self.by_class), self.classes_per_batch, replace=True)
            yield [i for c in classes for i in self.rng.choice(self.by_class[c], self.images_per_batch, replace=True)]


class Embeddings:
    """
    Calculates embeddings for dataset presented in loader. Should be created once,
    preferably at before starting training, to prevent performing same calculations whenever
    model needs to be evaluated, because backbone pass-through is usually expensive.
    """

    def __init__(self, model: EmbeddingModel, loader: DataLoader[Sample]) -> None:
        self.model = model
        self.cached = model.extract_features(loader, DEVICE)

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor]:
        features, labels = self.cached
        return self.model.embed_features(features), labels

    def features(self) -> tuple[torch.Tensor, torch.Tensor]:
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
        self.optimizer = torch.optim.AdamW(
            [
                {"params": model.head.parameters(), "lr": learning_cfg.lr, "weight_decay": learning_cfg.weight_decay},
                *self.loss_fn.param_groups(),
            ]
        )
        self.samples_per_epoch = len(cast(ImageDataset, loader.dataset))
        self.progress = progress
        self.batch_task = progress.add_task("Samples", total=self.samples_per_epoch)
        self.epochs_done = 0

    def epoch(self) -> float:
        self.epochs_done += 1
        self.progress.reset(
            self.batch_task, total=self.samples_per_epoch, description=f"Epoch {self.samples_per_epoch} samples"
        )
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
    model: EmbeddingModel, learning_cfg: LearningConfig, cv: Sequence[DatasetFold], classes: list[str], rng: np.random.Generator
) -> tuple[dict[int, ModelState], dict[int, list[AccumulatedMetrics]]]:
    """
    Runs cross-validation loop on previously prepared dataset.
    Each result is logged and stored, early stopping is applied as well to prevent overfitting.
    """
    model = model.to(DEVICE)
    initial_head = copy.deepcopy(model.head.state_dict())
    epochs = learning_cfg.epochs

    result: dict[int, list[AccumulatedMetrics]] = {}
    states: dict[int, ModelState] = {}

    for i, fold in enumerate(cv, start=1):
        model.head.load_state_dict(initial_head)
        model.eval()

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

        gallery_embed = Embeddings(model, gallery_loader)
        val_embed = Embeddings(model, val_loader)

        gallery_features, gallery_labels = gallery_embed.features()
        val_features, val_labels = val_embed.features()

        sim = similarity_matrix(gallery_features, val_features)
        baseline = AccumulatedMetrics.from_sim_matrix(sim, gallery_labels, val_labels)
        logger.info(f"F{i}: Backbone score:\n\t{baseline.as_string(classes)}")

        if learning_cfg.loss.requires_positive_pairs and (sampler_cfg := learning_cfg.sampler) is not None:
            sampler = PKSampler(fold.train.targets, sampler_cfg, rng)
            if sampler_cfg.hard_frac > 0:
                sampler.set_neighbors(gallery_features, gallery_labels)
            train_loader = DataLoader(
                fold.train,
                batch_sampler=sampler,
                num_workers=learning_cfg.n_workers,
                worker_init_fn=_seed_worker,
            )
        else:
            train_loader = DataLoader(
                fold.train,
                shuffle=True,
                batch_size=learning_cfg.batch_size,
                num_workers=learning_cfg.n_workers,
                worker_init_fn=_seed_worker,
            )

        metrics: list[AccumulatedMetrics] = []
        best_state = copy.deepcopy(model.head.state_dict())
        best_mrp = -1.0
        epochs_without_improvement = 0
        with _training_progress() as progress:
            trainer = _Trainer(learning_cfg, model, train_loader, progress)
            epoch_task = progress.add_task(f"F{i} epochs", total=epochs)
            for epoch in range(epochs):
                start = time.perf_counter()
                loss = trainer.epoch()
                elapsed = time.perf_counter() - start
                progress.advance(epoch_task)

                gallery_embeddings, gallery_labels = gallery_embed()
                val_embeddings, val_labels = val_embed()
                sim = similarity_matrix(gallery_embeddings, val_embeddings)
                metric = AccumulatedMetrics.from_sim_matrix(sim, gallery_labels, val_labels)
                logger.info(
                    f"F{i}: epoch {epoch + 1}/{epochs}:\n\ttime={elapsed:.2f}s loss={loss:.4f}\n\t{metric.as_string(classes)}"
                )
                metrics.append(metric)

                if metric.mrp > best_mrp:
                    best_mrp = metric.mrp
                    best_state = copy.deepcopy(model.head.state_dict())
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= learning_cfg.early_stopping_threshold:
                        logger.info(f"F{i}: early stopping, best MRP={best_mrp:.4f}")
                        break

        result[i] = metrics
        states[i] = best_state

    model.head.load_state_dict(initial_head)
    return states, result


def best_epochs(results: dict[int, list[AccumulatedMetrics]]) -> int:
    """Takes the epoch with the highest validation MAP@R in each cross-validation fold and returns the median."""
    best = [max(range(len(metrics)), key=lambda i: metrics[i].mrp) + 1 for metrics in results.values()]
    return int(np.median(best))


def final_training(
    model: EmbeddingModel,
    learning_cfg: LearningConfig,
    final: DatasetFinal,
    classes: list[str],
    rng: np.random.Generator,
    epochs: int,
) -> tuple[ModelState, AccumulatedMetrics]:
    """
    Train on the full training set for a fixed number of epochs, then evaluate on the test set.
    There is no validation during training. The epoch count comes from cross-validation.
    """
    model = model.to(DEVICE)
    initial_head = copy.deepcopy(model.head.state_dict())

    gallery_loader = DataLoader(
        final.gallery,
        batch_size=learning_cfg.batch_size,
        num_workers=learning_cfg.n_workers,
        worker_init_fn=_seed_worker,
    )

    if learning_cfg.loss.requires_positive_pairs and (sampler_cfg := learning_cfg.sampler) is not None:
        sampler = PKSampler(final.train.targets, sampler_cfg, rng)
        if sampler_cfg.hard_frac > 0:
            sampler.set_neighbors(*model.extract_features(gallery_loader, DEVICE))
        train_loader = DataLoader(
            final.train,
            batch_sampler=sampler,
            num_workers=learning_cfg.n_workers,
            worker_init_fn=_seed_worker,
        )
    else:
        train_loader = DataLoader(
            final.train,
            shuffle=True,
            batch_size=learning_cfg.batch_size,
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

    final_state = copy.deepcopy(model.head.state_dict())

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

    model.head.load_state_dict(initial_head)
    return final_state, metrics

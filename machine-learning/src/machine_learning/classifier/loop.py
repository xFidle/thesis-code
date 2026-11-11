from collections import defaultdict
from collections.abc import Generator

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel
from pytorch_metric_learning import losses, miners
from torch.utils.data import DataLoader, Sampler

from machine_learning.classifier.config import JSONConfig
from machine_learning.classifier.dataset import DatasetsBundle
from machine_learning.classifier.model import EmbeddingModel

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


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
    reciprocal_ranks = 1.0 / first_positive.float()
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


def trainig_loop(
    learning_cfg: LearningConfig, model: EmbeddingModel, bundle: DatasetsBundle, rng: np.random.Generator
) -> None:
    model = model.to(DEVICE)
    for train, gallery, val in bundle.folds():
        sampler = PKSampler(train.targets, learning_cfg.sampler, rng)

        train_loader = DataLoader(train, batch_sampler=sampler, num_workers=learning_cfg.n_workers)
        gallery_loader = DataLoader(gallery, batch_size=learning_cfg.batch_size)
        val_loader = DataLoader(val, batch_size=learning_cfg.batch_size)

        gallery_embeddings, gallery_labels = model.extract_embeddings(gallery_loader, DEVICE)
        val_embeddings, val_labels = model.extract_embeddings(val_loader, DEVICE)
        gallery_embeddings, gallery_labels = gallery_embeddings.to(DEVICE), gallery_labels.to(DEVICE)
        val_embeddings, val_labels = val_embeddings.to(DEVICE), val_labels.to(DEVICE)

        optimizer = torch.optim.AdamW(model.head.parameters(), lr=learning_cfg.lr)
        loss_fn = losses.TripletMarginLoss(margin=learning_cfg.batch_hard_triplet_loss_margin)
        miner = miners.BatchHardMiner()

        for epoch in range(learning_cfg.epochs):
            model.train()
            training_losses: list[float] = []

            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                embeddings = model.forward(images)
                optimizer.zero_grad()
                loss = loss_fn(embeddings, labels, miner(embeddings, labels))
                loss.backward()
                optimizer.step()  # pyright: ignore[reportUnknownMemberType]
                training_losses.append(loss.item())

            model.eval()
            recall_values = recall_at_k(gallery_embeddings, gallery_labels, val_embeddings, val_labels, (1, 3, 5, 10))
            mrp_value = mrp(gallery_embeddings, gallery_labels, val_embeddings, val_labels)

            print(f"{epoch}/{learning_cfg.epochs}")
            for k, v in recall_values.items():
                print(f"Recall@{k}: {v}")
            print(f"MRP: {mrp_value}")

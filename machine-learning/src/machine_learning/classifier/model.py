from __future__ import annotations

from itertools import pairwise
from typing import Self

import torch
import torch.nn.functional as F
from pydantic import BaseModel
from torch import nn
from torch.utils.data import DataLoader
from transformers import DINOv3ViTModel

from machine_learning.classifier.config import JSONConfig
from machine_learning.classifier.dataset import Sample

# TODO: add convnext as second configurable model, not only dinov3


class HeadConfig(BaseModel, frozen=True):
    hidden_dims: list[int]
    embedding_dim: int
    dropout: float


class ModelConfig(JSONConfig, frozen=True):
    backbone: str
    freeze_backbone: bool
    head: HeadConfig


class EmbeddingHead(nn.Module):
    def __init__(self, in_dim: int, cfg: HeadConfig) -> None:
        super().__init__()
        dims = [in_dim, *cfg.hidden_dims]
        layers: list[nn.Module] = []
        for a, b in pairwise(dims):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(cfg.dropout)]
        layers.append(nn.Linear(dims[-1], cfg.embedding_dim))
        self.net = nn.Sequential(*layers)
        self.n = cfg.embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class EmbeddingModel(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.frozen_backbone = cfg.freeze_backbone
        self.backbone = DINOv3ViTModel.from_pretrained(cfg.backbone)  # pyright: ignore[reportUnknownMemberType]
        self.backbone.requires_grad_(not cfg.freeze_backbone)
        self.head = EmbeddingHead(self.backbone.config.hidden_size, cfg.head)

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        if self.frozen_backbone:
            self.backbone.eval()
        return self

    def features(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.backbone(pixel_values=pixels).pooler_output

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(pixels))

    @torch.no_grad
    def extract_embeddings(self, loader: DataLoader[Sample], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(loader.dataset)  # pyright: ignore[reportArgumentType]
        embeddings, labels = torch.empty(n, self.head.n), torch.empty(n)
        offset = 0
        for images, label in loader:
            features = self.forward(images.to(device))
            batch_size = features.size(0)
            embeddings[offset : offset + batch_size, :] = features
            labels[offset : offset + batch_size] = label
            offset += batch_size
        return embeddings, labels

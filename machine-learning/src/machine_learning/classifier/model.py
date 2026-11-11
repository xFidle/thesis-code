from __future__ import annotations

from collections.abc import Callable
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
        out = nn.Linear(dims[-1], in_dim)
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)
        layers.append(out)
        self.net = nn.Sequential(*layers)
        self.n = in_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x + self.net(x), dim=-1)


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

    def _collect(
        self, loader: DataLoader[Sample], device: torch.device, fn: Callable[[torch.Tensor], torch.Tensor], dim: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(loader.dataset)  # pyright: ignore[reportArgumentType]
        outputs, labels = torch.empty(n, dim, device=device), torch.empty(n, device=device)
        offset = 0
        for images, label in loader:
            output = fn(images.to(device))
            batch_size = output.size(0)
            outputs[offset : offset + batch_size, :] = output
            labels[offset : offset + batch_size] = label
            offset += batch_size
        return outputs, labels

    @torch.no_grad
    def extract_features(self, loader: DataLoader[Sample], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return self._collect(loader, device, self.features, self.backbone.config.hidden_size)

    @torch.no_grad
    def extract_embeddings(self, loader: DataLoader[Sample], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return self._collect(loader, device, self.forward, self.head.n)

    @torch.no_grad
    def embed_features(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features)

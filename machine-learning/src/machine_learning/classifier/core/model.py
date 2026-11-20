from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise
from typing import Any, Literal, Self

import torch
import torch.nn.functional as F
from pydantic import BaseModel
from torch import nn
from torch.utils.data import DataLoader

from machine_learning.classifier.core.backbone import BackboneConfig, build_backbone
from machine_learning.classifier.core.dataset import Sample
from machine_learning.classifier.core.optuna import Suggestable
from machine_learning.config import YAMLConfig

type ModelState = dict[str, Any]


class HeadConfig(BaseModel, frozen=True):
    hidden_dims: list[int]
    embedding_dim: int
    dropout: Suggestable[float]
    loss_func: Suggestable[Literal["ReLU", "GELU"]]

    def loss_function(self) -> type[torch.nn.Module]:
        mappings = {"ReLU": nn.ReLU, "GELU": nn.GELU}
        return mappings[self.loss_func]


class ModelConfig(YAMLConfig, frozen=True):
    backbone: BackboneConfig
    head: HeadConfig


class EmbeddingHead(nn.Module):
    def __init__(self, in_dim: int, cfg: HeadConfig) -> None:
        super().__init__()
        dims = [in_dim, *cfg.hidden_dims]
        layers: list[nn.Module] = []
        for a, b in pairwise(dims):
            layers += [nn.Linear(a, b), nn.BatchNorm1d(b), cfg.loss_function()(), nn.Dropout(cfg.dropout)]
        layers.append(nn.Linear(dims[-1], cfg.embedding_dim))
        self.net = nn.Sequential(*layers)
        self.n = cfg.embedding_dim

    @classmethod
    def from_state(cls, in_dim: int, cfg: HeadConfig, model_state: ModelState) -> Self:
        head = cls(in_dim, cfg)
        head.load_state_dict(model_state)
        return head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class EmbeddingModel(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.backbone = build_backbone(cfg.backbone)
        self.backbone.requires_grad_(False)
        self.head = EmbeddingHead(self.backbone.out_dim, cfg.head)

    @classmethod
    def from_state(cls, cfg: ModelConfig, head_state: ModelState) -> Self:
        model = cls(cfg)
        model.head.load_state_dict(head_state)
        return model

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        self.backbone.eval()
        return self

    def features(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.backbone(pixels)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(pixels))

    def _collect(
        self, loader: DataLoader[Sample], device: torch.device, fn: Callable[[torch.Tensor], torch.Tensor], dim: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(loader.dataset)  # pyright: ignore[reportArgumentType]
        outputs, labels = torch.empty(n, dim, device=device), torch.empty(n, dtype=torch.long, device=device)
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
        return self._collect(loader, device, self.features, self.backbone.out_dim)

    @torch.no_grad
    def extract_embeddings(self, loader: DataLoader[Sample], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return self._collect(loader, device, self.forward, self.head.n)

    @torch.no_grad
    def embed_features(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features)

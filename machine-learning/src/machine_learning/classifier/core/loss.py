from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Annotated, Any, ClassVar, Literal

import torch
from pydantic import BaseModel, Field
from pytorch_metric_learning import losses, miners
from torch import nn

from machine_learning.classifier.core.optuna import Suggestable


class MetricLoss(nn.Module, ABC):
    @abstractmethod
    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor: ...
    @abstractmethod
    def param_groups(self) -> list[dict[str, Any]]: ...


class _MinedPairLoss(MetricLoss):
    def __init__(self, fn: losses.BaseMetricLossFunction, miner: miners.BaseMiner) -> None:
        super().__init__()
        self.fn = fn
        self.miner = miner

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.fn(embeddings, labels, self.miner(embeddings, labels))

    def param_groups(self) -> list[dict[str, Any]]:
        return []


class _AngledLoss(MetricLoss):
    def __init__(self, fn: losses.BaseMetricLossFunction, lr: float) -> None:
        super().__init__()
        self.fn = fn
        self.lr = lr

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.fn(embeddings, labels)

    def param_groups(self) -> list[dict[str, Any]]:
        return [{"params": list(self.fn.parameters()), "lr": self.lr, "weight_decay": 0.0}]


class TripletConfig(BaseModel, frozen=True):
    name: Literal["triplet"] = "triplet"
    requires_positive_pairs: ClassVar[bool] = True

    margin: Suggestable[float] = 0.2
    mining: Suggestable[Literal["all", "hard", "semihard", "easy"]] = "semihard"


class TripletLoss(_MinedPairLoss):
    def __init__(self, cfg: TripletConfig) -> None:
        super().__init__(
            losses.TripletMarginLoss(margin=cfg.margin),
            miners.TripletMarginMiner(margin=cfg.margin, type_of_triplets=cfg.mining),
        )


class MultiSimilarityConfig(BaseModel, frozen=True):
    name: Literal["multi_similarity"] = "multi_similarity"
    requires_positive_pairs: ClassVar[bool] = True

    alpha: Suggestable[float] = 2.0
    beta: Suggestable[float] = 50.0
    base: Suggestable[float] = 0.5
    miner_epsilon: Suggestable[float] = 0.1


class MultiSimilarityLoss(_MinedPairLoss):
    def __init__(self, cfg: MultiSimilarityConfig) -> None:
        super().__init__(
            losses.MultiSimilarityLoss(alpha=cfg.alpha, beta=cfg.beta, base=cfg.base),
            miners.MultiSimilarityMiner(epsilon=cfg.miner_epsilon),
        )


class CosFaceConfig(BaseModel, frozen=True):
    name: Literal["cosface"] = "cosface"
    requires_positive_pairs: ClassVar[bool] = False

    margin: Suggestable[float] = 0.35
    scale: Suggestable[float] = 30
    lr: Suggestable[float] = 0.01


class CosFaceLoss(_AngledLoss):
    def __init__(self, cfg: CosFaceConfig, n_classes: int, embedding_dim: int) -> None:
        super().__init__(
            losses.CosFaceLoss(n_classes, embedding_dim, cfg.margin, cfg.scale),
            cfg.lr,
        )


class ArcFaceConfig(BaseModel, frozen=True):
    name: Literal["arcface"] = "arcface"
    requires_positive_pairs: ClassVar[bool] = False

    margin: float = 0.35
    scale: float = 30
    lr: float = 0.01


class ArcFaceLoss(_AngledLoss):
    def __init__(self, cfg: ArcFaceConfig, n_classes: int, embedding_dim: int) -> None:
        super().__init__(
            losses.ArcFaceLoss(n_classes, embedding_dim, cfg.margin, cfg.scale),
            cfg.lr,
        )


type LossConfig = Annotated[CosFaceConfig | TripletConfig | MultiSimilarityConfig | ArcFaceConfig, Field(discriminator="name")]


def build_loss_fn(cfg: LossConfig, n_classes: int, embedding_dim: int) -> MetricLoss:
    match cfg.name:
        case "triplet":
            return TripletLoss(cfg)
        case "multi_similarity":
            return MultiSimilarityLoss(cfg)
        case "cosface":
            return CosFaceLoss(cfg, n_classes, embedding_dim)
        case "arcface":
            return ArcFaceLoss(cfg, n_classes, embedding_dim)

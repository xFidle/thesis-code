from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, Field
from torch import nn
from transformers.models.convnextv2.modeling_convnextv2 import ConvNextV2Model
from transformers.models.dinov3_vit.modeling_dinov3_vit import DINOv3ViTModel
from transformers.models.resnet.modeling_resnet import ResNetModel

from machine_learning.classifier.core.optuna import Suggestable


@dataclass(frozen=True)
class TimingsMS:
    mean: float
    median: float
    std: float
    p95: float

    @classmethod
    def measure(cls, inference: Callable[[torch.Tensor], Any], pixels: torch.Tensor, warmup: int, iterations: int) -> TimingsMS:
        def sync() -> None:
            if pixels.is_cuda:
                torch.cuda.synchronize(pixels.device)

        for _ in range(warmup):
            inference(pixels)

        times: list[float] = []
        for _ in range(iterations):
            sync()
            start = time.perf_counter()
            inference(pixels)
            sync()
            times.append((time.perf_counter() - start) * 1000)
        ms = np.asarray(times)
        return cls(mean=ms.mean(), std=ms.std(ddof=1), median=np.median(ms), p95=np.percentile(ms, 95))


class Backbone(nn.Module, ABC):
    out_dim: int

    @abstractmethod
    def forward(self, pixels: torch.Tensor) -> torch.Tensor: ...


type DINOv3Pooling = Literal["cls", "cls_patch_mean"]


class DINOv3Config(BaseModel, frozen=True):
    name: Literal["dinov3"] = "dinov3"
    checkpoint: str = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    pooling: Suggestable[DINOv3Pooling] = "cls"


class DINOv3Backbone(Backbone):
    def __init__(self, cfg: DINOv3Config) -> None:
        super().__init__()
        self.model = DINOv3ViTModel.from_pretrained(cfg.checkpoint)  # pyright: ignore[reportUnknownMemberType]
        self.pooling: DINOv3Pooling = cfg.pooling
        self.n_prefix_tokens = 1 + self.model.config.num_register_tokens
        hidden_size = self.model.config.hidden_size
        self.out_dim = 2 * hidden_size if cfg.pooling == "cls_patch_mean" else hidden_size

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        output = self.model(pixel_values=pixels)
        match self.pooling:
            case "cls":
                return output.pooler_output
            case "cls_patch_mean":
                patch_mean = output.last_hidden_state[:, self.n_prefix_tokens :].mean(dim=1)
                return torch.cat([output.pooler_output, patch_mean], dim=-1)


class ConvNeXtV2Config(BaseModel, frozen=True):
    name: Literal["convnextv2"] = "convnextv2"
    checkpoint: str = "facebook/convnextv2-base-22k-224"


class ConvNeXtV2Backbone(Backbone):
    def __init__(self, cfg: ConvNeXtV2Config) -> None:
        super().__init__()
        self.model = ConvNextV2Model.from_pretrained(cfg.checkpoint, ignore_mismatched_sizes=False)  # pyright: ignore[reportUnknownMemberType]
        hidden_sizes = self.model.config.hidden_sizes
        assert hidden_sizes is not None
        self.out_dim = hidden_sizes[-1]

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=pixels).pooler_output


class ResNetConfig(BaseModel, frozen=True):
    name: Literal["resnet"] = "resnet"
    checkpoint: str = "microsoft/resnet-50"


class ResNetBackbone(Backbone):
    def __init__(self, cfg: ResNetConfig) -> None:
        super().__init__()
        self.model = ResNetModel.from_pretrained(cfg.checkpoint)  # pyright: ignore[reportUnknownMemberType]
        hidden_sizes = self.model.config.hidden_sizes
        assert hidden_sizes is not None
        self.out_dim = hidden_sizes[-1]

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=pixels).pooler_output.flatten(1)


type BackboneConfig = Annotated[DINOv3Config | ConvNeXtV2Config | ResNetConfig, Field(discriminator="name")]


def build_backbone(cfg: BackboneConfig) -> Backbone:
    match cfg.name:
        case "dinov3":
            return DINOv3Backbone(cfg)
        case "convnextv2":
            return ConvNeXtV2Backbone(cfg)
        case "resnet":
            return ResNetBackbone(cfg)

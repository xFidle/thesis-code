# TODAY
# 1. loda dinov3
# 2. caluclate embedding [cls token]
# 3. embeding head
# 4. prepare datasets based on ratio


# 5. strong augmentations for images
# 6. training loop with triplet loss
# 7. recall at k
from __future__ import annotations

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from machine_learning.classifier.config import JSONConfig
from pydantic import BaseModel

type FloatPair = tuple[float, float]
type IntPair = tuple[int, int]


class TransformationConfig(BaseModel, frozen=True, extra="forbid"):
    size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


def basic_tf(transformation_cfg: TransformationConfig) -> list[A.BasicTransform]:
    t = transformation_cfg
    return [
        A.Normalize(mean=t.mean, std=t.std),
        ToTensorV2(),
    ]


def eval_tf(transformation_cfg: TransformationConfig) -> A.Compose:
    t = transformation_cfg
    return A.Compose(
        [
            A.Resize(t.size, t.size),
            *basic_tf(t),
        ]
    )


class BasicAugmentationConfig(BaseModel, frozen=True, extra="forbid"):
    crop_scale: FloatPair
    crop_ratio: FloatPair
    flip_p: float
    brightness: FloatPair
    contrast: FloatPair
    saturation: FloatPair
    hue: FloatPair


class RealAugmentationConfig(BasicAugmentationConfig, frozen=True, extra="forbid"): ...


def real_tf(transformation_cfg: TransformationConfig, augmentation_cfg: RealAugmentationConfig) -> A.Compose:
    t, a = transformation_cfg, augmentation_cfg
    return A.Compose(
        [
            A.RandomResizedCrop(size=(t.size, t.size), scale=a.crop_scale, ratio=a.crop_ratio),
            A.HorizontalFlip(p=a.flip_p),
            A.ColorJitter(brightness=a.brightness, contrast=a.contrast, saturation=a.saturation, hue=a.hue),
            *basic_tf(t),
        ]
    )


class RenderedAugmentationConfig(RealAugmentationConfig, frozen=True, extra="forbid"):
    blur_p: float
    blur_limit: IntPair
    defocus_radius: IntPair
    noise_p: float
    noise_std: FloatPair
    jpeg_p: float
    jpeg_quality: IntPair


def rendered_tf(transformation_cfg: TransformationConfig, augmentation_cfg: RenderedAugmentationConfig) -> A.Compose:
    t, a = transformation_cfg, augmentation_cfg
    return A.Compose(
        [
            A.RandomResizedCrop(size=(t.size, t.size), scale=a.crop_scale, ratio=a.crop_ratio),
            A.HorizontalFlip(p=a.flip_p),
            A.ColorJitter(brightness=a.brightness, contrast=a.contrast, saturation=a.saturation, hue=a.hue),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=a.blur_limit),
                    A.MotionBlur(blur_limit=a.blur_limit),
                    A.Defocus(radius=a.defocus_radius),
                ],
                p=a.blur_p,
            ),
            A.GaussNoise(std_range=a.noise_std, p=a.noise_p),
            A.ImageCompression(quality_range=a.jpeg_quality, p=a.jpeg_p),
            *basic_tf(t),
        ]
    )


class AugmentationsConfig(JSONConfig, frozen=True):
    transformation: TransformationConfig
    real: RealAugmentationConfig
    rendered: RenderedAugmentationConfig


class Augmentations:
    def __init__(self, pipeline: A.Compose, rng: np.random.Generator) -> None:
        self.pipeline = pipeline
        self.pipeline.set_random_seed(int(rng.integers(0, 2**32 - 1)))

    def __call__(self, img: np.ndarray) -> torch.Tensor:
        return self.pipeline(image=img)["image"]

from __future__ import annotations

import random
from collections.abc import Generator, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Self

import albumentations as A  # pyright: ignore[reportMissingTypeStubs]
import cv2
import numpy as np
import torch
from pydantic import BaseModel, field_validator
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

from machine_learning.classifier.core.augmentations import Augmentations, AugmentationsConfig, eval_tf, real_tf, rendered_tf

type Sample = tuple[torch.Tensor, int]


@dataclass(frozen=True)
class DatasetTransforms:
    """
    Different augmenetations pipelines. Real and rendered images get separate pipelines
    because renders need extra augmentation to look like photos (JPEG compression, Gaussian blur).
    Eval has no random transforms, so metrics from different epochs are comparable.
    """

    real: A.Compose
    rendered: A.Compose
    eval: A.Compose

    @classmethod
    def from_config(cls, augmentations_config: AugmentationsConfig) -> Self:
        return cls(
            real=real_tf(augmentations_config.transformation, augmentations_config.real),
            rendered=rendered_tf(augmentations_config.transformation, augmentations_config.rendered),
            eval=eval_tf(augmentations_config.transformation),
        )


@dataclass(frozen=True)
class Entry:
    path: Path
    label: int
    transform: Augmentations


def load_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise OSError(f"Cannot read image: {path}")
    return np.asarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


class ImageDataset(Dataset[Sample]):
    """
    Torch dataset for not only raw images, but also their respective transformtions.
    Each entry has its own transform, which lets one dataset mix real and rendered images.
    """

    def __init__(self, entries: list[Entry]) -> None:
        self.entries = entries

    @property
    def targets(self) -> list[int]:
        return [e.label for e in self.entries]

    @property
    def n_classes(self) -> int:
        return max(self.targets) + 1

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, i: int) -> Sample:
        e = self.entries[i]
        return e.transform(load_rgb(e.path)), e.label

    def reseed(self, seed: int) -> None:
        """Reseeds workers because they inherit the same augmentation RNG state and would augment identically."""
        rng, rnd = np.random.default_rng(seed), random.Random(seed)
        for transform in {id(e.transform): e.transform for e in self.entries}.values():
            transform.reseed(rng, rnd)


def mix_datasets(train_idx: list[int], n_real: int, n_rendered: int, rng: np.random.Generator) -> tuple[list[int], list[int]]:
    real_idx = rng.choice(train_idx, n_real, replace=False).tolist()
    rendered_idx = rng.choice(np.arange(n_rendered), len(train_idx) - n_real, replace=False).tolist()
    return real_idx, rendered_idx


@dataclass(frozen=True)
class LabeledFiles:
    """Index of one dataset root, kept apart from transforms so the same files can become train and eval entries."""

    classes: list[str]
    targets: list[int]
    files: list[Path]

    @classmethod
    def scan(cls, root: Path) -> LabeledFiles:
        """
        Scans directory to find dataset's images. Labels are indices into the sorted class folders,
        so real and rendered roots with the same folders get the same labels.
        """
        files: list[Path] = []
        targets: list[int] = []
        classes = sorted(d.name for d in root.iterdir() if d.is_dir())
        for label, name in enumerate(classes):
            for path in sorted((root / name).rglob("*")):
                if path.is_file() and path.suffix.lower() in {".jpg", ".png", ".jpeg"}:
                    files.append(path)
                    targets.append(label)
        return cls(classes=classes, targets=targets, files=files)

    def __len__(self) -> int:
        return len(self.files)

    def entries(self, indices: Sequence[int], transform: Augmentations) -> list[Entry]:
        return [Entry(self.files[i], self.targets[i], transform) for i in indices]


class DatasetConfig(BaseModel):
    real_frac: float
    real_dataset: Path
    rendered_dataset: Path

    @cached_property
    def real(self) -> LabeledFiles:
        return LabeledFiles.scan(self.real_dataset)

    @cached_property
    def rendered(self) -> LabeledFiles:
        rendered = LabeledFiles.scan(self.rendered_dataset)
        if self.real.classes != rendered.classes:
            raise ValueError(
                f"Number of classes in real and rendered datasets are not equal: {self.real.classes} != {rendered.classes}"
            )
        return rendered


class CrossValidationConfig(DatasetConfig):
    n_folds: int

    @field_validator("n_folds")
    @classmethod
    def check_n_folds(cls, value: int) -> int:
        l, h = 3, 10
        if value not in range(l, h + 1):
            raise ValueError(f"Number of folds should be in range [{l}, {h}]")
        return value


@dataclass(frozen=True)
class DatasetFold:
    train: ImageDataset
    gallery: ImageDataset
    val: ImageDataset


@dataclass(frozen=True)
class CrossValidationDataset:
    """Dataset index, used in training process. Contains all information needed to perform k-fold cross-validation."""

    classes: list[str]
    cv: list[DatasetFold]

    @classmethod
    def create(cls, cfg: CrossValidationConfig, tf: DatasetTransforms, rng: np.random.Generator) -> Self:
        """
        Groups by source and keeps photos from the same page on one side of a split, since near-duplicates would inflate scores.
        Validation is real-only because real photos are the deployment input.
        """
        return cls._split(cfg, tf, rng, cfg.n_folds)

    @classmethod
    def holdout(cls, cfg: CrossValidationConfig, tf: DatasetTransforms, rng: np.random.Generator) -> Self:
        """
        Keeps only the first of n_folds folds, giving a single train/validation split for hyperparameter tuning,
        where running every fold per trial is too expensive. Splitting follows the same grouping rules as create.
        """
        return cls._split(cfg, tf, rng, 1)

    @classmethod
    def _split(cls, cfg: CrossValidationConfig, tf: DatasetTransforms, rng: np.random.Generator, n_kept: int) -> Self:
        real = cfg.real
        rendered = cfg.rendered

        real_tf = Augmentations(tf.real)
        rendered_tf = Augmentations(tf.rendered)
        eval_tf = Augmentations(tf.eval)

        sources = [p.parent.name for p in real.files]
        sgkf = StratifiedGroupKFold(n_splits=cfg.n_folds, shuffle=True, random_state=int(rng.integers(0, 2**32 - 1)))
        folds = [idx.tolist() for _, idx in sgkf.split(sources, real.targets, groups=sources)]  # pyright: ignore[reportUnknownMemberType]

        cv: list[DatasetFold] = []
        for k, val_idx in enumerate(folds[:n_kept]):
            train_idx = [i for j, fold in enumerate(folds) if j != k for i in fold]
            real_idx, rendered_idx = mix_datasets(train_idx, round(len(train_idx) * cfg.real_frac), len(rendered), rng)
            fold_train = ImageDataset(real.entries(real_idx, real_tf) + rendered.entries(rendered_idx, rendered_tf))
            fold_gallery = ImageDataset(real.entries(real_idx, eval_tf) + rendered.entries(rendered_idx, eval_tf))
            fold_val = ImageDataset(real.entries(val_idx, eval_tf))
            cv.append(DatasetFold(fold_train, fold_gallery, fold_val))

        return cls(classes=real.classes, cv=cv)

    def folds(self) -> Generator[DatasetFold]:
        yield from self.cv


class EvaluationConfig(DatasetConfig):
    test_dataset: Path

    @cached_property
    def test(self) -> LabeledFiles:
        test = LabeledFiles.scan(self.test_dataset)
        if self.real.classes != test.classes:
            raise ValueError(
                f"Number of classes in real and test datasets are not equal: {self.real.classes} != {test.classes}"
            )
        return test


@dataclass(frozen=True)
class FinalDataset:
    train: ImageDataset
    gallery: ImageDataset
    test: ImageDataset


@dataclass(frozen=True)
class EvaluationDataset:
    """Dataset index, used for final evaluation. Contains all training data, with no validation split, and test dataset for final evaluation."""

    classes: list[str]
    dataset: FinalDataset

    @classmethod
    def create(cls, cfg: EvaluationConfig, tf: DatasetTransforms, rng: np.random.Generator) -> Self:
        """Create one final dataset used for ultimate evaluation."""
        real = cfg.real
        rendered = cfg.rendered
        test = cfg.test

        real_tf = Augmentations(tf.real)
        rendered_tf = Augmentations(tf.rendered)
        eval_tf = Augmentations(tf.eval)

        train_idx = np.arange(0, len(real)).tolist()
        real_idx, rendered_idx = mix_datasets(train_idx, round(len(train_idx) * cfg.real_frac), len(rendered), rng)
        train = ImageDataset(real.entries(real_idx, real_tf) + rendered.entries(rendered_idx, rendered_tf))
        gallery = ImageDataset(real.entries(real_idx, eval_tf) + rendered.entries(rendered_idx, eval_tf))
        test = ImageDataset(test.entries(np.arange(0, len(test)).tolist(), eval_tf))
        dataset = FinalDataset(train=train, gallery=gallery, test=test)

        return cls(classes=real.classes, dataset=dataset)

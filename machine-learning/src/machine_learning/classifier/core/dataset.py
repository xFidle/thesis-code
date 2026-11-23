from __future__ import annotations

import random
from collections.abc import Generator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import albumentations as A  # pyright: ignore[reportMissingTypeStubs]
import cv2
import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

from machine_learning.classifier.core.augmentations import Augmentations, AugmentationsConfig, eval_tf, real_tf, rendered_tf
from machine_learning.config import YAMLConfig

type Sample = tuple[torch.Tensor, int]


class DatasetConfig(YAMLConfig, frozen=True):
    n_folds: int
    real_frac: float
    real_dataset: Path
    rendered_dataset: Path
    test_dataset: Path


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


@dataclass(frozen=True)
class DatasetFold:
    train: ImageDataset
    gallery: ImageDataset
    val: ImageDataset


@dataclass(frozen=True)
class DatasetFinal:
    train: ImageDataset
    gallery: ImageDataset
    test: ImageDataset


@dataclass(frozen=True)
class DatasetsBundle:
    """Dataset index, used in training process. Contains all information needed to perform both cross-validation and final training on full dataset."""

    classes: list[str]
    cv: list[DatasetFold]
    final: DatasetFinal

    @classmethod
    def create(cls, cfg: DatasetConfig, tf: DatasetTransforms, rng: np.random.Generator) -> DatasetsBundle:
        """
        Groups by source and keeps photos from the same page on one side of a split, since near-duplicates would inflate scores.
        One of the n_folds + 1 groups is the test set, unused by both cross-validation and final training.
        Validation and test are real-only because real photos are the deployment input.
        """
        real = LabeledFiles.scan(cfg.real_dataset)
        rendered = LabeledFiles.scan(cfg.rendered_dataset)
        test = LabeledFiles.scan(cfg.test_dataset)
        assert real.classes == rendered.classes, f"{len(real.classes)} [real] != {len(rendered.classes)} [rendered]"
        assert real.classes == test.classes, f"{len(real.classes)} [real] != {len(test.classes)} [test]"

        real_tf = Augmentations(tf.real)
        rendered_tf = Augmentations(tf.rendered)
        eval_tf = Augmentations(tf.eval)

        sources = [p.parent.name for p in real.files]
        sgkf = StratifiedGroupKFold(n_splits=cfg.n_folds, shuffle=True, random_state=int(rng.integers(0, 2**32 - 1)))
        folds = [idx.tolist() for _, idx in sgkf.split(sources, real.targets, groups=sources)]  # pyright: ignore[reportUnknownMemberType]

        def mixed(train_idx: list[int]) -> tuple[ImageDataset, ImageDataset]:
            n_real = round(len(train_idx) * cfg.real_frac)
            real_idx = rng.choice(train_idx, n_real, replace=False).tolist()
            rendered_idx = rng.choice(len(rendered), len(train_idx) - n_real, replace=False).tolist()
            train = ImageDataset(real.entries(real_idx, real_tf) + rendered.entries(rendered_idx, rendered_tf))
            gallery = ImageDataset(real.entries(real_idx, eval_tf) + rendered.entries(rendered_idx, eval_tf))
            return train, gallery

        cv: list[DatasetFold] = []
        for k, val_idx in enumerate(folds):
            fold_train, fold_gallery = mixed([i for j, fold in enumerate(folds) if j != k for i in fold])
            fold_val = ImageDataset(real.entries(val_idx, eval_tf))
            cv.append(DatasetFold(fold_train, fold_gallery, fold_val))

        full_train, full_gallery = mixed([i for fold in folds for i in fold])
        full_test = ImageDataset(test.entries(np.arange(0, len(test)).tolist(), eval_tf))
        final = DatasetFinal(full_train, full_gallery, full_test)
        return cls(classes=real.classes, cv=cv, final=final)

    def folds(self) -> Generator[DatasetFold]:
        yield from self.cv

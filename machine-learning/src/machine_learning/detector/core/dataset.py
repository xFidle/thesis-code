from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np

from machine_learning.config import YAMLConfig


@dataclass(frozen=True)
class Splits:
    train_idx: Sequence[int]
    val_idx: Sequence[int]
    test_idx: Sequence[int] | None

    @classmethod
    def random(cls, n: int, rng: np.random.Generator, share: float = 0.15, extract_test: bool = True) -> Self:
        indices = rng.permutation(n)
        if extract_test:
            train_end = int((1 - 2 * share) * n)
            val_end = int((1 - share) * n)
            return cls(
                train_idx=indices[:train_end].tolist(),
                val_idx=indices[train_end:val_end].tolist(),
                test_idx=indices[val_end:].tolist(),
            )
        else:
            train_end = int((1 - share) * n)
            return cls(
                train_idx=indices[:train_end].tolist(),
                val_idx=indices[train_end:].tolist(),
                test_idx=None,
            )


class YOLODataset(YAMLConfig, frozen=True):
    path: Path
    train: list[str]
    val: list[str]
    test: list[str] | None = None
    names: dict[int, str]

    @staticmethod
    def from_split(root: Path, images: list[Path], splits: Splits, names: dict[int, str], output: Path) -> Path:
        dataset_path = output / "data.yaml"
        dataset = YOLODataset(
            path=root.resolve(),
            train=[str(images[i].relative_to(root)) for i in splits.train_idx],
            val=[str(images[i].relative_to(root)) for i in splits.val_idx],
            test=[str(images[i].relative_to(root)) for i in splits.test_idx] if splits.test_idx is not None else None,
            names=names,
        )
        dataset.save(dataset_path)
        return dataset_path

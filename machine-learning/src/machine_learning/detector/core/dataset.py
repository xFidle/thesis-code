from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np

from machine_learning.config import YAMLConfig


@dataclass(frozen=True)
class Holdout:
    dev: list[Path]
    test: list[Path]

    @classmethod
    def load(cls, file: Path, root: Path, images: list[Path]) -> Self:
        test = sorted(root / line for line in file.read_text(encoding="utf-8").split())
        assert not (set(test) - set(images)), "Test images should refer only to exisiting images."
        dev = [p for p in images if p not in test]
        return cls(dev=dev, test=test)

    def split_train_val(self, rng: np.random.Generator, share: float = 0.15) -> tuple[list[Path], list[Path]]:
        indices: list[int] = rng.permutation(len(self.dev)).tolist()
        n_val = round(share * len(self.dev))
        return sorted(self.dev[i] for i in indices[n_val:]), sorted(self.dev[i] for i in indices[:n_val])


class YOLODataset(YAMLConfig, frozen=True):
    path: Path
    names: dict[int, str]
    train: list[str] | None = None
    val: list[str] | None = None
    test: list[str] | None = None

    @staticmethod
    def create(
        root: Path,
        names: dict[int, str],
        output: Path,
        train: list[Path] | None = None,
        val: list[Path] | None = None,
        test: list[Path] | None = None,
    ) -> Path:
        train_set, val_set, test_set = set(train or []), set(val or []), set(test or [])
        assert not ((train_set | val_set) & test_set), "Test images should not leak into train or val split."
        # assert not (train_set & val_set), "Val images should not leak into train split"

        def _rel(images: list[Path] | None) -> list[str] | None:
            return [str(p.relative_to(root)) for p in images] if images is not None else None

        dataset_path = output / "data.yaml"
        YOLODataset(
            path=root.resolve().relative_to(Path.cwd()),
            names=names,
            train=_rel(train),
            val=_rel(val),
            test=_rel(test),
        ).save(dataset_path)
        return dataset_path

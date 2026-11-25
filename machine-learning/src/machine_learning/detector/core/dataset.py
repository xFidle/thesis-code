from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from machine_learning.config import YAMLConfig


class YOLODataset(YAMLConfig, frozen=True):
    path: Path
    train: str
    val: str
    test: str | None = None
    names: dict[int, str]

    def create_split(self, train_idx: Sequence[int], val_idx: Sequence[int], output: Path) -> YOLODataset:
        output.mkdir(exist_ok=True, parents=True)
        dataset = YOLODataset(path=self.path, train="train.txt", val="val.txt", names=self.names)
        (output / "train.txt").write_text("\n".join(str(self.images[i].relative_to(self.path)) for i in train_idx))
        (output / "val.txt").write_text("\n".join(str(self.images[i].relative_to(self.path)) for i in val_idx))
        dataset.save(output / "data.yaml")
        return dataset

    def create_final(self, output: Path) -> YOLODataset:
        assert self.test is not None, "Dataset has no test split."
        output.mkdir(exist_ok=True, parents=True)
        dataset = YOLODataset(path=self.path, train="train.txt", val=self.val, test=self.test, names=self.names)
        (output / "train.txt").write_text("\n".join(str(p.relative_to(self.path)) for p in self.images))
        dataset.save(output / "data.yaml")
        return dataset

    @property
    def images(self) -> list[Path]:
        train_images = [p for p in sorted((self.path / self.train).iterdir()) if p.is_file()]
        val_images = [p for p in sorted((self.path / self.val).iterdir()) if p.is_file()]
        return train_images + val_images

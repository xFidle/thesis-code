from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image


def dict_rounding_factory(fields: list[tuple[str, Any]]) -> dict[str, Any]:
    def _round(value: Any) -> Any:
        if isinstance(value, float):
            return np.round(value, 2)
        if isinstance(value, (list, tuple)):
            return [_round(item) for item in value]  # pyright: ignore[reportUnknownVariableType]
        return value

    return {key: _round(value) for key, value in fields}


class Sample(Protocol):
    def render(self) -> Image.Image: ...
    def manifest(self, image: Path) -> dict[str, Any]: ...


class ModelOutput:
    """Rendered images of one model and their records, one json line per image."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)

    @property
    def samples_file(self) -> Path:
        return self.directory / "samples.jsonl"

    def image_path(self, index: int) -> Path:
        return self.directory / f"{index:04d}.png"

    def already_rendered(self, resave: bool) -> int:
        text = "" if resave or not self.samples_file.exists() else self.samples_file.read_text()
        complete = text[: text.rfind("\n") + 1]
        self.samples_file.write_text(complete)
        return complete.count("\n")

    def append(self, index: int, image: Image.Image, record: dict[str, Any]) -> None:
        image.save(self.image_path(index))
        with open(self.samples_file, "a") as samples:
            samples.write(json.dumps(record) + "\n")


def render_frames(
    output: ModelOutput, create: Callable[[int], Sample], start: int, total: int, advance: Callable[[], None]
) -> None:
    for index in range(start, total):
        frame = create(index)
        output.append(index, frame.render(), frame.manifest(output.image_path(index)))
        advance()


class DatasetOutput:
    """Output directory of the whole dataset, holding the config it was rendered with."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def manifest_file(self) -> Path:
        return self.root / "manifest.json"

    def model(self, model_id: str) -> ModelOutput:
        return ModelOutput(self.root / model_id)

    def config_changed(self, expected: dict[str, Any]) -> bool:
        return self.manifest_file.exists() and json.loads(self.manifest_file.read_text()) != expected

    def write_manifest(self, expected: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_file.write_text(json.dumps(expected, indent=2))

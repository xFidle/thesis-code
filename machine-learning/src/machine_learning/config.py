from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Self, TextIO

import torch
import yaml
from pydantic import BaseModel

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


class YAMLConfig(BaseModel, frozen=True):
    @classmethod
    def load(cls, file: Path, context: dict[str, Any] | None = None) -> Self:
        with file.open(encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f), context=context)

    def save(self, file: Path) -> None:
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.model_dump(mode="json", by_alias=True), f, sort_keys=False, default_flow_style=False)


class _StderrHandler(logging.StreamHandler[TextIO]):
    def emit(self, record: logging.LogRecord) -> None:
        self.stream = sys.stderr
        super().emit(record)


def setup_root_logger(level: str, files: list[Path] | None = None) -> None:
    file_handlers: list[logging.Handler] = []
    for file in files or []:
        file.parent.mkdir(exist_ok=True, parents=True)
        file_handlers.append(logging.FileHandler(file, encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format="%(levelname)s [%(asctime)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[_StderrHandler(), *file_handlers],
        force=True,
    )

    ultralytics_logger = logging.getLogger("ultralytics")
    for handler in file_handlers:
        ultralytics_logger.addHandler(handler)

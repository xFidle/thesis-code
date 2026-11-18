from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Self, TextIO

import yaml
from pydantic import BaseModel


class YAMLConfig(BaseModel, frozen=True):
    @classmethod
    def load(cls, file: Path) -> Self:
        with file.open(encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f))


class _StderrHandler(logging.StreamHandler[TextIO]):
    def emit(self, record: logging.LogRecord) -> None:
        self.stream = sys.stderr
        super().emit(record)


def setup_root_logger(level: str, files: list[Path] | None = None) -> None:
    handlers: list[logging.Handler] = [_StderrHandler()]
    for file in files or []:
        file.parent.mkdir(exist_ok=True, parents=True)
        handlers.append(logging.FileHandler(file, encoding="utf-8"))
    logging.basicConfig(
        level=level,
        format="%(levelname)s [%(asctime)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )

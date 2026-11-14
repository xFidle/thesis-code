from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, Field, field_validator


class JSONConfig(BaseModel, frozen=True):
    @classmethod
    def load(cls, file: Path) -> Self:
        return cls.model_validate_json(file.read_text())


type StreamName = Literal["stdout", "stderr"]
type LogOutput = StreamName | Path


class LoggerConfig(BaseModel, frozen=True):
    level: str = Field(default_factory=lambda: logging.getLevelName(logging.INFO))
    outputs: set[LogOutput] = Field(default_factory=lambda: {"stderr"})
    format_string: str = "%(levelname)s [%(asctime)s]: %(message)s"
    date_format: str = "%Y-%m-%d %H:%M:%S"

    @field_validator("outputs", mode="after")
    @classmethod
    def check_outputs(cls, values: set[LogOutput]) -> set[LogOutput]:
        if len(values) == 0:
            raise ValueError("Logger must configure at least one output.")
        if {"stdout", "stderr"} <= values:
            raise ValueError("Both stdout and stderr configured as handlers.")
        return values

    @classmethod
    def from_outputs(cls, level: str, file_outputs: list[Path] | None, stream_output: StreamName | None) -> Self:
        outputs = set[LogOutput](file_outputs or [])
        if stream_output is not None:
            outputs.add(stream_output)
        return cls(level=level, outputs=outputs)


def _make_handler(output: LogOutput) -> logging.Handler:
    match output:
        case "stdout":
            return logging.StreamHandler(stream=sys.stdout)
        case "stderr":
            return logging.StreamHandler(stream=sys.stderr)
        case Path():
            output.parent.mkdir(exist_ok=True, parents=True)
            return logging.FileHandler(output, encoding="utf-8")


def setup_root_logger(cfg: LoggerConfig) -> None:
    logger = logging.getLogger()
    logger.setLevel(cfg.level)
    logger.handlers.clear()

    formatter = logging.Formatter(cfg.format_string, cfg.date_format)
    for output in cfg.outputs:
        handler = _make_handler(output)
        handler.setLevel(cfg.level)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

from __future__ import annotations

from pathlib import Path
from typing import Self

from pydantic import BaseModel


class JSONConfig(BaseModel, frozen=True):
    @classmethod
    def load(cls, file: Path) -> Self:
        return cls.model_validate_json(file.read_text())

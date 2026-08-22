from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Iterator

from scraper.models import SetsCatalog, SourceName

_REGISTRY: dict[SourceName, Downloader] = {}
logger = logging.getLogger(__name__)


class Downloader(ABC):
    """
    Base for a single downloadable LEGO sets.
    Subclasses self-register in DOWNLOADERS.
    """

    NAME: ClassVar[SourceName]

    logger: logging.LoggerAdapter[logging.Logger]

    def __init_subclass__(cls, register: bool = True, **kw: dict[str, Any]) -> None:
        super().__init_subclass__(**kw)
        if register:
            _REGISTRY[cls.NAME] = cls()
            cls.logger = logging.LoggerAdapter(logger, {"scope": cls.NAME})

    @abstractmethod
    def download(self, url: str, set_id: str, output_dir: Path) -> None: ...


def get_downloader_by_name(name: SourceName) -> Downloader:
    return _REGISTRY[name]

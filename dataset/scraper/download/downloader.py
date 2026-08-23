from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

from scraper.models import SetsCatalog, SourceName

_REGISTRY: dict[SourceName, type[Downloader]] = {}
logger = logging.getLogger(__name__)


class Downloader(ABC):
    """
    Base for a single downloadable LEGO sets.
    Subclasses self-register in DOWNLOADERS.
    """

    NAME: ClassVar[SourceName]

    logger: logging.LoggerAdapter[logging.Logger]

    def __init__(self, catalog: SetsCatalog) -> None:
        self.catalog_as_dict = {set.id: set for set in catalog.sets}

    def __init_subclass__(cls, register: bool = True, **kw: dict[str, Any]) -> None:
        super().__init_subclass__(**kw)
        if register:
            _REGISTRY[cls.NAME] = cls
            cls.logger = logging.LoggerAdapter(logger, {"scope": cls.NAME})

    @abstractmethod
    async def download_batch(self, set_ids: list[str], output_dir: Path) -> tuple[int, int]: ...


def get_downloader_by_name(name: SourceName) -> type[Downloader]:
    return _REGISTRY[name]

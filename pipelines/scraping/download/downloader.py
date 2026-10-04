from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Protocol, TypeAlias

from typing_extensions import override

from common.progress import StageProgress
from scraping.download.models import DownloadMetadata, ProgressTracker
from scraping.models import SetsCatalog, SourceName

Registry: TypeAlias = "dict[SourceName, type[Downloader]]"

_REGISTRY: Registry = {}


class DryRunable(Protocol):
    dry_run: Callable[..., Any]


class Downloader(ABC, DryRunable):
    """
    Base for a single downloadable LEGO sets.
    Subclasses self-register in DOWNLOADERS.
    """

    NAME: ClassVar[SourceName]

    logger: logging.LoggerAdapter[logging.Logger]

    def __init__(self, catalog: SetsCatalog, progress: StageProgress | None) -> None:
        self.catalog = catalog
        self.catalog_as_dict = {set.id: set for set in catalog.sets}
        self.progress = progress

    def __init_subclass__(cls, register: bool = True, **kw: dict[str, Any]) -> None:
        super().__init_subclass__(**kw)
        if register:
            _REGISTRY[cls.NAME] = cls
            cls.logger = logging.LoggerAdapter(logging.getLogger(cls.__module__), {"scope": cls.NAME})

    def _tracker(self, total: int) -> ProgressTracker:
        advance = self.progress.item(self.NAME, total) if self.progress else lambda: None
        return ProgressTracker(total=total, logger=self.logger, advance=advance)

    @override
    async def dry_run(self, set_ids: list[str]) -> list[str]:
        """
        Default answer for a source whose sets need no resolving: every asked set is one this downloader would fetch.
        Sources that only learn what they can offer by hitting the network override this and report what they resolved.
        """
        for set_id in set_ids:
            self.logger.debug(f"Would download {set_id!r}")
        return set_ids

    @abstractmethod
    async def download_batch(self, set_ids: list[str], output_dir: Path) -> DownloadMetadata:
        """
        Contract every downloader implements: fetch the given sets into 'output_dir' and report how it went.
        A set that cannot be fetched must be counted, not raised; only DownloadError ends the batch.
        """
        ...


def get_downloader_by_name(name: SourceName) -> type[Downloader]:
    """
    The downloader registered for 'name'.
    Downloaders register on import, so they are imported on first lookup.
    """
    from scraping.download import downloaders  # noqa: F401

    return _REGISTRY[name]


def registered_downloaders() -> list[SourceName]:
    return list(_REGISTRY.keys())

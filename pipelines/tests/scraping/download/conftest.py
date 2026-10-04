from __future__ import annotations

from collections.abc import Iterator
from typing import TypeAlias

import pytest

import scraping.download.downloader as downloader_module
from scraping.download.downloader import Downloader
from scraping.models import SourceName

Registry: TypeAlias = dict[SourceName, type[Downloader]]


@pytest.fixture
def registry() -> Iterator[Registry]:
    import scraping.download.downloaders  # noqa: F401

    original = dict(downloader_module._REGISTRY)
    downloader_module._REGISTRY.clear()

    yield downloader_module._REGISTRY

    downloader_module._REGISTRY.update(original)

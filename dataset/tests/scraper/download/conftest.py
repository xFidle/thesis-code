from __future__ import annotations

from collections.abc import Iterator

import pytest

import scraper.download.downloader as downloader_module
from scraper.download.downloader import Downloader
from scraper.models import SourceName

type Registry = dict[SourceName, type[Downloader]]


@pytest.fixture
def registry() -> Iterator[Registry]:
    original = dict(downloader_module._REGISTRY)
    downloader_module._REGISTRY.clear()

    yield downloader_module._REGISTRY

    downloader_module._REGISTRY.update(original)

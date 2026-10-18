from __future__ import annotations

from collections.abc import Iterator

import pytest

import scraping.download.downloader as downloader_module
from scraping.download.downloader import Registry


@pytest.fixture
def registry() -> Iterator[Registry]:
    import scraping.download.downloaders  # noqa: F401

    original = dict(downloader_module._REGISTRY)
    downloader_module._REGISTRY.clear()

    yield downloader_module._REGISTRY

    downloader_module._REGISTRY.update(original)

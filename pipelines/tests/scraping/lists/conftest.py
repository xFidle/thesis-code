from __future__ import annotations

from collections.abc import Iterator

import pytest

import scraping.lists.source as source_module
from scraping.lists.source import Registry


@pytest.fixture
def registry() -> Iterator[Registry]:
    import scraping.lists.sources  # noqa: F401

    original = dict(source_module._REGISTRY)
    source_module._REGISTRY.clear()

    yield source_module._REGISTRY

    source_module._REGISTRY.update(original)

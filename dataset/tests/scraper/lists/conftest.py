from __future__ import annotations

from collections.abc import Iterator

import pytest

import scraper.lists.source as source_module
from scraper.lists.source import Registry


@pytest.fixture
def registry() -> Iterator[Registry]:
    original = dict(source_module._REGISTRY)

    yield source_module._REGISTRY

    source_module._REGISTRY.clear()
    source_module._REGISTRY.update(original)

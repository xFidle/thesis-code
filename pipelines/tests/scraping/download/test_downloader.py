from __future__ import annotations

from pathlib import Path

import pytest
from typing_extensions import override

from scraping.download.downloader import Downloader, Registry, get_downloader_by_name
from scraping.download.models import DownloadMetadata
from tests.scraping.conftest import DEFAULT_SOURCE, CatalogFactory, OverviewFactory


class StubDownloader(Downloader, register=False):
    NAME = DEFAULT_SOURCE

    @override
    async def download_batch(self, set_ids: list[str], output_dir: Path) -> DownloadMetadata:
        return DownloadMetadata(total=len(set_ids), successes=0)


# ==============================
# `Downloader.__init_subclass__`
# ==============================
@pytest.mark.parametrize(
    ("registered"),
    [
        True,
        False,
    ],
    ids=["registered", "opted-out"],
)
def test_a_subclass_registers_itself_unless_it_opts_out(registered: bool, registry: Registry) -> None:
    class ChildDownloader(StubDownloader, register=registered):
        NAME = DEFAULT_SOURCE

    assert (ChildDownloader in registry.values()) is registered
    name = ChildDownloader.NAME
    if registered:
        assert get_downloader_by_name(name) is ChildDownloader
    else:
        with pytest.raises(KeyError):
            _ = get_downloader_by_name(name)


# =======================
# `Downloader.__init__`
# =======================


def test_a_downloader_indexes_the_catalog_it_was_given_by_set_id(
    overview: OverviewFactory, catalog: CatalogFactory
) -> None:
    sets = [overview("75192"), overview("10179")]
    downloader = StubDownloader(catalog(*sets), None)
    assert downloader.catalog_as_dict == {"75192": sets[0], "10179": sets[1]}

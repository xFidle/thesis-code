from __future__ import annotations

from typing import Protocol, Self

from scraper.models import (
    ScrapeMetadata,
    ScrapeResult,
    SetOverview,
    SetsCatalog,
    SourceName,
    convert_results_to_catalog,
)

ANY_SOURCE = next(iter(SourceName))


class Mergeable(Protocol):
    def __add__(self, other: Self, /) -> Self: ...


def set_overview(
    id: str, name: str | None = None, source: SourceName = ANY_SOURCE, url: str | None = None
) -> SetOverview:
    name = name if name is not None else f"Set {id}"
    return SetOverview(id=id, name=name, source=source, url=url)


def sets_catalog(ids: list[str]) -> SetsCatalog:
    return convert_results_to_catalog([set_overview(id) for id in ids])


def scrape_result(ids: list[str], seen: int, kept: int, skipped: int) -> ScrapeResult:
    return ScrapeResult(
        catalog=sets_catalog(ids),
        metadata=ScrapeMetadata(seen=seen, kept=kept, skipped=skipped),
    )

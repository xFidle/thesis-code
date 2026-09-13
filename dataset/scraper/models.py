from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any


class SourceName(StrEnum):
    """
    Every source the pipeline knows, shared by the lists, comparison and download stages.
    STONE_WARS is reference-only: it has no downloader, so 'main.py' excludes it from '_DOWNLOADABLE'.
    """

    EUROBRICKS_LDR = "EUROBRICKS_LDR"
    EUROBRICKS_LDD = "EUROBRICKS_LDD"
    SEYMOURIA_LDR = "SEYMOURIA_LDR"
    SEYMOURIA_LDD = "SEYMOURIA_LDD"
    MECABRICKS = "MECABRICKS"
    STONE_WARS = "STONE_WARS"

    @property
    def normalized(self) -> str:
        return self.lower()

    @property
    def catalog_filename(self) -> str:
        return f"{self.normalized}.json"


def combine_source_names(*names: SourceName) -> str:
    return "_".join(sorted(n for n in names))


@dataclass(frozen=True)
class SetOverview:
    """
    One LEGO set as a single source lists it, before it's merged across sources into a catalog.
    'url' is the model download link, missing for sources that only confirm a set exists.
    """

    id: str
    name: str
    source: SourceName
    url: str | None = None


@dataclass(frozen=True)
class SetsCatalog:
    """
    Persisted output of the lists stage and shared input to comparison and download.
    Counts total vs. unique because a source can list the same set twice.
    """

    total_count: int
    unique_count: int
    sets: list[SetOverview]

    @property
    def sources(self) -> list[SourceName]:
        return sorted({s.source for s in self.sets})

    @property
    def name(self) -> str:
        return combine_source_names(*self.sources)

    @staticmethod
    def default() -> SetsCatalog:
        return SetsCatalog(total_count=0, unique_count=0, sets=[])

    @classmethod
    def load(cls, filepath: Path) -> SetsCatalog:
        with open(filepath) as file_handle:
            payload = json.load(file_handle)
        return cls._from_dict(payload)

    def save(self, filepath: Path) -> None:
        with open(filepath, "w") as file_handle:
            json.dump(self._to_dict(), file_handle, indent=2, ensure_ascii=True)

    @classmethod
    def _from_dict(cls, payload: dict[str, Any]) -> SetsCatalog:
        return cls(
            total_count=payload["total_count"],
            unique_count=payload["unique_count"],
            sets=[
                SetOverview(
                    id=item["id"],
                    name=item["name"],
                    source=SourceName(item["source"]),
                    url=item.get("url"),
                )
                for item in payload["sets"]
            ],
        )

    def _to_dict(self) -> dict[str, Any]:
        return asdict(self, dict_factory=lambda x: {k: v for (k, v) in x if v is not None})

    def __add__(self, other: SetsCatalog) -> SetsCatalog:
        return convert_results_to_catalog([*self.sets, *other.sets])


def convert_results_to_catalog(results: list[SetOverview]) -> SetsCatalog:
    total_count = len(results)
    unique_count = len({s.id for s in results})
    return SetsCatalog(
        total_count=total_count,
        unique_count=unique_count,
        sets=results,
    )

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from itertools import count
from pathlib import Path


class SourceName(StrEnum):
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
    id: str
    name: str
    source: SourceName
    url: str | None = None


@dataclass(frozen=True)
class SetsCatalog:
    total_count: int
    unique_count: int
    sets: list[SetOverview]

    @staticmethod
    def default() -> SetsCatalog:
        return SetsCatalog(total_count=0, unique_count=0, sets=[])

    @classmethod
    def load(cls, filepath: Path) -> SetsCatalog:
        with open(filepath) as file_handle:
            payload = json.load(file_handle)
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

    def save(self, filepath: Path) -> None:
        payload = asdict(self, dict_factory=lambda x: {k: v for (k, v) in x if v is not None})
        with open(filepath, "w") as file_handle:
            json.dump(payload, file_handle, indent=2, ensure_ascii=True)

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

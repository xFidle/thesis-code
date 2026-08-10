from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path


class SourceName(StrEnum):
    EUROBRICKS_LDR = "EUROBRICKS_LDR"
    EUROBRICKS_LDD = "EUROBRICKS_LDD"
    SEYMOURIA_LDR = "SEYMOURIA_LDR"
    SEYMOURIA_LDD = "SEYMOURIA_LDD"
    STONE_WARS = "STONE_WARS"


@dataclass
class SetOverview:
    id: str
    name: str
    source: SourceName
    url: str | None = None


@dataclass
class SetsCatalog:
    total_count: int
    unique_count: int
    sets: list[SetOverview]

    @classmethod
    def load(cls, filepath: Path) -> SetsCatalog:
        with open(filepath) as file_handle:
            payload = json.load(file_handle)
        return cls(
            total_count=payload["total_count"],
            unique_count=payload["unique_count"],
            sets=[SetOverview(**item) for item in payload["sets"]],
        )

    def save(self, filepath: Path) -> None:
        payload = asdict(self, dict_factory=lambda x: {k: v for (k, v) in x if v is not None})
        with open(filepath, "w") as file_handle:
            json.dump(payload, file_handle, indent=2, ensure_ascii=True)


def merge(s1: SetsCatalog, s2: SetsCatalog) -> SetsCatalog:
    merged_sets = [*s1.sets, *s2.sets]
    total_count = len(merged_sets)
    unique_count = len({s.id for s in merged_sets})
    return SetsCatalog(
        total_count=total_count,
        unique_count=unique_count,
        sets=merged_sets,
    )


def convert_results_to_catalog(results: list[SetOverview]) -> SetsCatalog:
    total_count = len(results)
    unique_count = len({s.id for s in results})
    return SetsCatalog(
        total_count=total_count,
        unique_count=unique_count,
        sets=results,
    )

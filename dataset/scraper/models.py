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

    def normalize(self) -> str:
        return self.value.lower()


def combine_source_names(*args: SourceName) -> str:
    return "_".join(sorted(a.normalize() for a in args))


def catalog_filename(*args: SourceName) -> str:
    return f"{combine_source_names(*args)}.json"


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


@dataclass(frozen=True)
class ScrapeMetadata:
    seen: int
    kept: int
    skipped: int

    @staticmethod
    def default() -> ScrapeMetadata:
        return ScrapeMetadata(seen=0, kept=0, skipped=0)

    @property
    def skip_rate(self) -> float:
        return self.skipped / self.seen if self.seen else 0.0

    def __add__(self, other: ScrapeMetadata) -> ScrapeMetadata:
        return ScrapeMetadata(
            seen=self.seen + other.seen,
            kept=self.kept + other.kept,
            skipped=self.skipped + other.skipped,
        )


@dataclass(frozen=True)
class ScrapeResult:
    catalog: SetsCatalog
    metadata: ScrapeMetadata

    @staticmethod
    def default() -> ScrapeResult:
        return ScrapeResult(catalog=SetsCatalog.default(), metadata=ScrapeMetadata.default())

    @property
    def summary(self) -> str:
        duplicates = self.catalog.total_count - self.catalog.unique_count
        fields = {
            "seen": self.metadata.seen,
            "kept": self.metadata.kept,
            "skipped": self.metadata.skipped,
            "duplicates": duplicates,
            "unique": self.catalog.unique_count,
            "skip_rate": f"{self.metadata.skip_rate:.1%}",
        }
        return " ".join(f"{key}={value}" for key, value in fields.items())

    def __add__(self, other: ScrapeResult) -> ScrapeResult:
        return ScrapeResult(
            catalog=self.catalog + other.catalog,
            metadata=self.metadata + other.metadata,
        )

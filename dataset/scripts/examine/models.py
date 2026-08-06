import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path


class SourceName(StrEnum):
    LDR = "LDR"
    LDD = "LDD"
    STONE_WARS = "STONE_WARS"


@dataclass
class SetOverview:
    id: str
    name: str
    url: str | None = None


@dataclass
class SetsCatalog:
    count: int
    sets: list[SetOverview]

    @classmethod
    def load(cls, filepath: Path) -> "SetsCatalog":
        with open(filepath) as file_handle:
            payload = json.load(file_handle)
        return cls(count=payload["count"], sets=[SetOverview(**item) for item in payload["sets"]])

    def save(self, filepath: Path) -> None:
        payload = asdict(self, dict_factory=lambda x: {k: v for (k, v) in x if v is not None})
        with open(filepath, "w") as file_handle:
            json.dump(payload, file_handle, indent=2, ensure_ascii=True)

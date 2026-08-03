from dataclasses import dataclass
from enum import StrEnum


class SourceName(StrEnum):
    LDR = "LDR"
    LDD = "LDD"
    STONE_WARS = "STONE_WARS"


@dataclass
class SetOverview:
    id: str
    name: str
    url: str | None = None

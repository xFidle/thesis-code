import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from scraper.models import SetsCatalog

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ComparisionRecord:
    count: int
    percent: float
    data: set[str]


@dataclass(frozen=True)
class ComparisionResult:
    common: ComparisionRecord
    missing: ComparisionRecord

    def save(self, filename: Path) -> None:
        with open(filename, "w") as file_handle:
            default_fn: Callable[[str | set[str]], list[str] | str] = lambda o: (
                sorted(o) if isinstance(o, set) else str(o)
            )
            json.dump(asdict(self), file_handle, indent=2, default=default_fn)


def compare_against(reference: SetsCatalog, candidate: SetsCatalog) -> ComparisionResult:
    reference_ids = {set.id for set in reference.sets}
    candidate_ids = {set.id for set in candidate.sets}

    intersection = reference_ids & candidate_ids
    intersection_percent = len(intersection) / len(reference_ids) * 100 if reference_ids else 0.0
    common = ComparisionRecord(
        count=len(intersection),
        percent=intersection_percent,
        data=intersection,
    )
    logger.info(
        "Found %d of %d reference sets in candidate (%.2f%%)",
        common.count,
        len(reference_ids),
        common.percent,
    )

    difference = reference_ids - candidate_ids
    difference_percent = len(difference) / len(reference_ids) * 100 if reference_ids else 0.0
    missing = ComparisionRecord(
        count=len(difference),
        percent=difference_percent,
        data=difference,
    )
    logger.info(
        "Missing %d of %d reference sets from candidate (%.2f%%)",
        missing.count,
        len(reference_ids),
        missing.percent,
    )

    return ComparisionResult(common=common, missing=missing)

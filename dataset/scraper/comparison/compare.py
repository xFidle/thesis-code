import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

from scraper.models import SetsCatalog

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ComparisionRecord:
    """
    One bucket of a comparison, kept alongside its share of the set it was measured against.
    The percent is relative to whichever catalog defines the bucket, so it is not comparable across buckets.
    """

    count: int
    percent: float
    data: set[str]


@dataclass(frozen=True)
class ComparisionResult:
    """
    Coverage of a candidate source against the reference one.
    The download stage reads 'common' to decide which sets a downloader is able to fetch.
    """

    common: ComparisionRecord
    missing: ComparisionRecord
    extra: ComparisionRecord

    def save(self, filename: Path) -> None:
        with open(filename, "w") as file_handle:

            def fn(o: str | set[str]) -> list[str] | str:
                return sorted(o) if isinstance(o, set) else str(o)

            json.dump(asdict(self), file_handle, indent=2, default=fn)

    @property
    def reference_count(self) -> int:
        return self.common.count + self.missing.count

    @property
    def candidate_count(self) -> int:
        return self.common.count + self.extra.count

    @property
    def summary(self) -> str:
        fields = {
            "reference": self.reference_count,
            "common": self.common.count,
            "missing": self.missing.count,
            "shared": f"{self.common.percent:.2f}%",
            "only_reference": f"{self.missing.percent:.2f}%",
            "only_candidate": f"{self.extra.percent:.2f}%",
        }
        return " ".join(f"{key}={value}" for key, value in fields.items())


def _calc_common(reference_ids: set[str], candidate_ids: set[str]) -> ComparisionRecord:
    intersection = reference_ids & candidate_ids
    intersection_percent = len(intersection) / len(reference_ids) * 100 if reference_ids else 0.0
    common = ComparisionRecord(count=len(intersection), percent=intersection_percent, data=intersection)
    return common


def _calc_missing(reference_ids: set[str], candidate_ids: set[str]) -> ComparisionRecord:
    difference = reference_ids - candidate_ids
    difference_percent = len(difference) / len(reference_ids) * 100 if reference_ids else 0.0
    missing = ComparisionRecord(
        count=len(difference),
        percent=difference_percent,
        data=difference,
    )
    return missing


def _calc_extra(reference_ids: set[str], candidate_ids: set[str]) -> ComparisionRecord:
    difference = candidate_ids - reference_ids
    difference_percent = len(difference) / len(candidate_ids) * 100 if candidate_ids else 0.0
    extra = ComparisionRecord(
        count=len(difference),
        percent=difference_percent,
        data=difference,
    )
    return extra


def compare_against(reference: SetsCatalog, candidate: SetsCatalog) -> ComparisionResult:
    """
    Entry point of the comparison stage: measures a candidate catalog against the reference one.
    Sets are matched by id alone, so differing URLs or titles never split a match.
    """
    reference_ids = {set.id for set in reference.sets}
    candidate_ids = {set.id for set in candidate.sets}
    return ComparisionResult(
        common=_calc_common(reference_ids, candidate_ids),
        missing=_calc_missing(reference_ids, candidate_ids),
        extra=_calc_extra(reference_ids, candidate_ids),
    )
